from __future__ import annotations

from typing import Dict, Optional

import torch

from .boundary_absorption_operator import BoundaryAbsorptionOperator
from .boundary_context_router import OpenBoundaryContextRouter, OpenBoundaryRouterConfig
from .denoiser_pytorch import Denoiser, DenoiserArchitectureConfig, NoiseEncoderConfig


BOUNDARY_SIDES = ("north", "south", "west", "east")


class BoundaryLatentAdapter(torch.nn.Module):
    """Small identity-initialized adapter for true-halo boundary latents."""

    def __init__(self, latent_size: int, hidden_size: int = 64, residual_scale: float = 0.1):
        super().__init__()
        self.residual_scale = float(residual_scale)
        self.net = torch.nn.Sequential(
            torch.nn.LayerNorm(latent_size),
            torch.nn.Linear(latent_size, int(hidden_size)),
            torch.nn.SiLU(),
            torch.nn.Linear(int(hidden_size), latent_size),
        )
        last = self.net[-1]
        if isinstance(last, torch.nn.Linear):
            torch.nn.init.zeros_(last.weight)
            torch.nn.init.zeros_(last.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.residual_scale * self.net(x)


class PhysicsProposalConditioner(torch.nn.Module):
    """Encode a deterministic physical proposal as denoiser evidence.

    The proposal is injected as a latent residual rather than replacing the
    diffusion residual reference.  A zero-initialized output projection makes
    enabling this module exactly neutral before fine-tuning.
    """

    def __init__(
        self,
        channel_count: int,
        latent_size: int,
        hidden_size: int = 128,
        residual_scale: float = 1.0,
    ) -> None:
        super().__init__()
        hidden_size = int(hidden_size)
        self.channel_count = int(channel_count)
        self.residual_scale = float(residual_scale)
        self.delta_projection = torch.nn.Linear(self.channel_count, hidden_size, bias=False)
        self.context_projection = torch.nn.Linear(4, hidden_size)
        self.hidden_norm = torch.nn.LayerNorm(hidden_size)
        self.output_projection = torch.nn.Linear(hidden_size, int(latent_size))
        torch.nn.init.zeros_(self.output_projection.weight)
        torch.nn.init.zeros_(self.output_projection.bias)

    def forward(
        self,
        proposal_delta: torch.Tensor,
        noise_levels: torch.Tensor,
        distance_to_boundary: torch.Tensor,
        inner_mask: torch.Tensor,
        halo_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        if proposal_delta.ndim != 3 or proposal_delta.shape[-1] != self.channel_count:
            raise ValueError(
                "hybrid_proposal_delta must be [B,N,C] with "
                f"C={self.channel_count}, got {tuple(proposal_delta.shape)}"
            )
        batch, nodes, _ = proposal_delta.shape
        sigma = torch.log1p(noise_levels.float()).view(batch, 1, 1).expand(batch, nodes, 1)
        context = torch.cat(
            [
                sigma,
                distance_to_boundary.float().unsqueeze(-1),
                inner_mask.float().unsqueeze(-1),
                halo_mask.float().unsqueeze(-1),
            ],
            dim=-1,
        )
        delta = proposal_delta.float().clamp(-6.0, 6.0)
        hidden = self.delta_projection(delta) + self.context_projection(context)
        hidden = torch.nn.functional.silu(self.hidden_norm(hidden))
        update = self.residual_scale * self.output_projection(hidden)
        valid = (inner_mask + halo_mask).clamp(0.0, 1.0).unsqueeze(-1)
        update = update * valid
        diagnostics = {
            "hybrid_condition_delta_rms": float(delta.detach().square().mean().sqrt().item()),
            "hybrid_condition_update_rms": float(update.detach().square().mean().sqrt().item()),
            "hybrid_condition_noise_mean": float(noise_levels.detach().float().mean().item()),
        }
        return update, diagnostics


class OpenBoundaryMoCDenoiser(Denoiser):
    """OceanCast denoiser with Open-Boundary Mixture-of-Context routing.

    This class keeps the existing graph/mesh architecture intact. The only
    architectural change is an adaptive context mixture immediately after the
    input projector and noise embedding, before grid-to-mesh message passing.
    """

    def __init__(
        self,
        config: DenoiserArchitectureConfig,
        noise_encoder_config: Optional[NoiseEncoderConfig] = None,
        router_config: Optional[OpenBoundaryRouterConfig] = None,
    ):
        super().__init__(config=config, noise_encoder_config=noise_encoder_config)
        self.context_router = OpenBoundaryContextRouter(
            router_config
            or OpenBoundaryRouterConfig(
                latent_size=config.latent_size,
                var_layers=list(config.var_layers),
            )
        )
        self.last_router_diagnostics: dict = {}
        self._last_router_alpha_by_channel: Optional[torch.Tensor] = None
        self._last_boundary_latent: Optional[torch.Tensor] = None
        adapter_mode = str(getattr(self.context_router.config, "boundary_adapter_mode", "none")).lower()
        if adapter_mode in {"mlp", "residual_mlp", "adapter"}:
            self.boundary_latent_adapter = BoundaryLatentAdapter(
                latent_size=config.latent_size,
                hidden_size=int(getattr(self.context_router.config, "boundary_adapter_hidden_size", 64)),
                residual_scale=float(getattr(self.context_router.config, "boundary_adapter_residual_scale", 0.1)),
            )
            self.boundary_adapter_enabled = True
        else:
            self.boundary_latent_adapter = torch.nn.Identity()
            self.boundary_adapter_enabled = False
        boundary_absorption_cfg = getattr(self.context_router.config, "boundary_absorption", {}) or {}
        self.use_boundary_absorption_operator = bool(boundary_absorption_cfg.get("enabled", False)) and str(
            boundary_absorption_cfg.get("mode", "none")
        ).lower() not in {"", "none", "false"}
        if self.use_boundary_absorption_operator:
            self.boundary_absorption_operator = BoundaryAbsorptionOperator(
                latent_size=config.latent_size,
                channel_count=int(sum(config.var_layers)),
                config=boundary_absorption_cfg,
            )
        else:
            self.boundary_absorption_operator = None
        self.hybrid_proposal_conditioner: Optional[PhysicsProposalConditioner] = None
        self.hybrid_proposal_conditioner_enabled = False

    def enable_hybrid_proposal_conditioner(
        self,
        hidden_size: int = 128,
        residual_scale: float = 1.0,
    ) -> None:
        """Enable proposal conditioning without changing the base checkpoint path."""
        if self.hybrid_proposal_conditioner is not None:
            return
        reference = next(self.parameters())
        module = PhysicsProposalConditioner(
            channel_count=int(sum(self.config.var_layers)),
            latent_size=int(self.config.latent_size),
            hidden_size=int(hidden_size),
            residual_scale=float(residual_scale),
        ).to(device=reference.device, dtype=reference.dtype)
        self.hybrid_proposal_conditioner = module
        self.hybrid_proposal_conditioner_enabled = True

    @staticmethod
    def _expand_mask(mask: torch.Tensor, batch: int, nodes: int, device: torch.device) -> torch.Tensor:
        if mask.ndim == 1:
            mask = mask.view(1, -1)
        if mask.ndim == 2 and mask.shape[0] == 1 and batch > 1:
            mask = mask.expand(batch, -1)
        if mask.ndim != 2 or mask.shape[0] != batch or mask.shape[1] != nodes:
            raise ValueError(f"mask shape mismatch: expected [{batch}, {nodes}], got {tuple(mask.shape)}")
        return mask.to(device=device, dtype=torch.float32)

    def _select_active_context(
        self,
        boundary_context: Optional[Dict[str, torch.Tensor]],
        active_idx: torch.Tensor,
        use_compact_grid: bool,
        batch: int,
        nodes_active: int,
        device: torch.device,
        ocean_mask_active: Optional[torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        ctx = dict(boundary_context or {})
        out: dict[str, torch.Tensor] = {}
        for key in (
            "inner_mask",
            "halo_mask",
            "distance_to_boundary",
            "boundary_near_mask",
            "interior_mask",
            "lead_time",
            "router_features",
            "hybrid_proposal_delta",
            *tuple(f"boundary_side_mask_{side}" for side in BOUNDARY_SIDES),
            *tuple(f"boundary_side_weight_{side}" for side in BOUNDARY_SIDES),
        ):
            value = ctx.get(key)
            if value is None:
                continue
            value = value.to(device=device, dtype=torch.float32)
            if key in {"router_features", "hybrid_proposal_delta"}:
                if value.ndim == 1:
                    value = value.view(1, -1, 1).expand(batch, -1, -1)
                elif value.ndim == 2:
                    if value.shape[0] == 1 and batch > 1:
                        value = value.expand(batch, -1).unsqueeze(-1)
                    elif value.shape[0] == batch:
                        value = value.unsqueeze(-1)
                    else:
                        raise ValueError(f"{key} batch mismatch: expected {batch}, got {value.shape[0]}")
                elif value.ndim == 3:
                    if value.shape[0] == 1 and batch > 1:
                        value = value.expand(batch, -1, -1)
                    elif value.shape[0] != batch:
                        raise ValueError(f"{key} batch mismatch: expected {batch}, got {value.shape[0]}")
                else:
                    raise ValueError(f"{key} must be [N], [B,N], or [B,N,F], got {tuple(value.shape)}")
                if use_compact_grid and value.shape[1] != nodes_active:
                    value = value[:, active_idx]
                if value.shape[1] != nodes_active:
                    raise ValueError(f"{key} node mismatch: expected {nodes_active}, got {value.shape[1]}")
                out[key] = value
                continue
            if value.ndim == 1:
                value = value.view(1, -1).expand(batch, -1)
            elif value.ndim == 2 and value.shape[0] == 1 and batch > 1:
                value = value.expand(batch, -1)
            elif value.ndim == 2 and value.shape[0] != batch:
                raise ValueError(f"{key} batch mismatch: expected {batch}, got {value.shape[0]}")
            value = value.reshape(batch, -1)
            if value.shape[1] == 1 and nodes_active > 1:
                value = value.expand(batch, nodes_active)
            elif use_compact_grid and value.shape[1] != nodes_active:
                value = value[:, active_idx]
            if value.shape[1] != nodes_active:
                raise ValueError(f"{key} node mismatch: expected {nodes_active}, got {value.shape[1]}")
            out[key] = value

        if "inner_mask" not in out:
            if ocean_mask_active is not None:
                out["inner_mask"] = ocean_mask_active.float()
            else:
                out["inner_mask"] = torch.ones(batch, nodes_active, device=device)
        if "halo_mask" not in out:
            out["halo_mask"] = torch.zeros(batch, nodes_active, device=device)
        if "distance_to_boundary" not in out:
            out["distance_to_boundary"] = out["inner_mask"].float()
        return out

    def _build_boundary_latent(self, grid_nodes: torch.Tensor, ctx: dict[str, torch.Tensor]) -> torch.Tensor:
        halo_mask = ctx["halo_mask"].clamp(0.0, 1.0)
        halo_weight = halo_mask.unsqueeze(-1)
        denom = halo_weight.sum(dim=1, keepdim=True).clamp_min(1.0)
        global_summary = (grid_nodes * halo_weight).sum(dim=1, keepdim=True) / denom

        mode = str(getattr(self.context_router.config, "boundary_context_mode", "global")).lower()
        if mode not in {"side_aware", "side-aware", "segment", "segmented"}:
            return torch.where(halo_weight > 0.5, grid_nodes, global_summary.expand_as(grid_nodes))

        side_sum = torch.zeros_like(grid_nodes)
        side_weight_sum = torch.zeros_like(halo_weight)
        has_any_side = False
        for side in BOUNDARY_SIDES:
            mask = ctx.get(f"boundary_side_mask_{side}")
            weight = ctx.get(f"boundary_side_weight_{side}")
            if mask is None or weight is None:
                continue
            side_mask = mask.to(device=grid_nodes.device, dtype=grid_nodes.dtype).clamp(0.0, 1.0).unsqueeze(-1)
            side_weight = weight.to(device=grid_nodes.device, dtype=grid_nodes.dtype).clamp(0.0, 1.0).unsqueeze(-1)
            side_count = side_mask.sum(dim=1, keepdim=True)
            valid = (side_count > 0).to(dtype=grid_nodes.dtype)
            side_summary = (grid_nodes * side_mask).sum(dim=1, keepdim=True) / side_count.clamp_min(1.0)
            side_sum = side_sum + side_weight * valid * side_summary.expand_as(grid_nodes)
            side_weight_sum = side_weight_sum + side_weight * valid
            has_any_side = True

        if not has_any_side:
            return torch.where(halo_weight > 0.5, grid_nodes, global_summary.expand_as(grid_nodes))

        side_summary = side_sum / side_weight_sum.clamp_min(1e-6)
        fallback = global_summary.expand_as(grid_nodes)
        side_summary = torch.where(side_weight_sum > 1e-6, side_summary, fallback)
        return torch.where(halo_weight > 0.5, grid_nodes, side_summary)

    def _apply_open_boundary_router(
        self,
        grid_nodes: torch.Tensor,
        noise_levels: torch.Tensor,
        boundary_context: Optional[Dict[str, torch.Tensor]],
        active_idx: torch.Tensor,
        use_compact_grid: bool,
        ocean_mask_active: Optional[torch.Tensor],
        physical_state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch, nodes, _ = grid_nodes.shape
        ctx = self._select_active_context(
            boundary_context=boundary_context,
            active_idx=active_idx,
            use_compact_grid=use_compact_grid,
            batch=batch,
            nodes_active=nodes,
            device=grid_nodes.device,
            ocean_mask_active=ocean_mask_active,
        )
        inner_mask = ctx["inner_mask"].clamp(0.0, 1.0)
        distance = ctx["distance_to_boundary"].clamp(0.0, 1.0)
        halo_mask = ctx["halo_mask"].clamp(0.0, 1.0)
        hybrid_condition_diagnostics: dict[str, float] = {}
        proposal_delta = ctx.get("hybrid_proposal_delta")
        if (
            self.hybrid_proposal_conditioner_enabled
            and self.hybrid_proposal_conditioner is not None
            and proposal_delta is not None
        ):
            proposal_update, hybrid_condition_diagnostics = self.hybrid_proposal_conditioner(
                proposal_delta=proposal_delta,
                noise_levels=noise_levels,
                distance_to_boundary=distance,
                inner_mask=inner_mask,
                halo_mask=halo_mask,
            )
            grid_nodes = grid_nodes + proposal_update.to(dtype=grid_nodes.dtype)
        boundary_latent = self._build_boundary_latent(grid_nodes, ctx)
        boundary_latent = self.boundary_latent_adapter(boundary_latent)

        sigma = torch.log1p(noise_levels.float()).view(batch, 1, 1).expand(batch, nodes, 1)
        lead_time = ctx.get("lead_time")
        if lead_time is None:
            lead_feature = torch.zeros(batch, nodes, 1, device=grid_nodes.device, dtype=torch.float32)
        else:
            lead_feature = self._expand_mask(lead_time, batch, nodes, grid_nodes.device).unsqueeze(-1)

        router_features = [
            distance.unsqueeze(-1),
            inner_mask.unsqueeze(-1),
            halo_mask.unsqueeze(-1),
            sigma,
            lead_feature,
        ]
        extra = ctx.get("router_features")
        if extra is not None:
            if extra.ndim == 2:
                extra = extra.unsqueeze(-1)
            router_features.append(extra.to(device=grid_nodes.device, dtype=torch.float32))
        router_features_t = torch.cat(router_features, dim=-1)

        force_inner = bool((boundary_context or {}).get("force_inner", False))
        mixed, diagnostics = self.context_router(
            inner_latent=grid_nodes,
            boundary_latent=boundary_latent,
            router_features=router_features_t,
            force_inner=force_inner,
        )
        self._last_router_alpha_by_channel = diagnostics.pop("_alpha_by_channel_live", None)
        if self.use_boundary_absorption_operator and self.boundary_absorption_operator is not None:
            mixed, absorption_aux = self.boundary_absorption_operator(
                mixed_latent=mixed,
                inner_latent=grid_nodes,
                boundary_latent=boundary_latent,
                alpha_by_channel=self._last_router_alpha_by_channel,
                boundary_context=ctx,
                physical_state=physical_state,
            )
            diagnostics["boundary_absorption"] = absorption_aux
        else:
            diagnostics["boundary_absorption"] = {
                "enabled": False,
                "mode": "none",
                "alpha_raw_mean": float(diagnostics.get("alpha_boundary_mean", 0.0)),
                "alpha_eff_mean": float(diagnostics.get("alpha_boundary_mean", 0.0)),
                "sponge_weight_mean": 0.0,
                "inflow_gate_mean": 0.0,
                "outflow_gate_mean": 0.0,
                "tracer_correction_norm": 0.0,
                "fallback": "disabled",
            }
        self._last_boundary_latent = boundary_latent
        diagnostics["boundary_context_mode"] = str(getattr(self.context_router.config, "boundary_context_mode", "global"))
        diagnostics["boundary_adapter_enabled"] = bool(self.boundary_adapter_enabled)
        diagnostics["hybrid_proposal_conditioner_enabled"] = bool(self.hybrid_proposal_conditioner_enabled)
        diagnostics.update(hybrid_condition_diagnostics)
        diagnostics["router_context_masks"] = {
            "halo": ctx["halo_mask"].detach(),
            "boundary_near": ctx.get("boundary_near_mask", torch.zeros_like(ctx["halo_mask"])).detach(),
            "interior": ctx.get("interior_mask", torch.zeros_like(ctx["halo_mask"])).detach(),
        }
        self.last_router_diagnostics = diagnostics
        scale = float(self.context_router.config.residual_scale)
        if scale == 1.0:
            return mixed
        return grid_nodes + scale * (mixed - grid_nodes)

    def _apply_channelwise_output_blend(self, output: torch.Tensor) -> torch.Tensor:
        cfg = self.context_router.config
        if not bool(getattr(cfg, "channelwise_output_blend", False)):
            return output
        scale = float(getattr(cfg, "output_blend_scale", 0.0))
        if scale <= 0.0:
            return output
        alpha = self._last_router_alpha_by_channel
        boundary_latent = self._last_boundary_latent
        if alpha is None or boundary_latent is None:
            return output
        if alpha.shape[0] != output.shape[0] or alpha.shape[1] != output.shape[1] or alpha.shape[2] != output.shape[2]:
            return output
        boundary_output = self.output_projector(boundary_latent).to(dtype=output.dtype)
        alpha = alpha.to(device=output.device, dtype=output.dtype)
        blended = alpha[..., 0] * output + alpha[..., 1] * boundary_output
        return output + scale * (blended - output)

    def forward(
        self,
        inputs: torch.Tensor,
        noisy_targets: torch.Tensor,
        noise_levels: torch.Tensor,
        forcings: Optional[torch.Tensor] = None,
        static_features: Optional[torch.Tensor] = None,
        input_coords: Optional[Dict] = None,
        ocean_mask: Optional[torch.Tensor] = None,
        boundary_context: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        batch, n_grid, _ = inputs.shape
        active_idx = self.active_grid_indices
        use_compact_grid = active_idx.numel() > 0 and active_idx.numel() != n_grid
        if active_idx.numel() == 0:
            active_idx = torch.arange(n_grid, device=inputs.device)
        active_idx = active_idx.to(inputs.device)

        if use_compact_grid:
            inputs_active = inputs[:, active_idx]
            noisy_targets_active = noisy_targets[:, active_idx]
            forcings_active = forcings[:, active_idx] if forcings is not None else None
            static_active = static_features[:, active_idx] if static_features is not None else None
        else:
            inputs_active = inputs
            noisy_targets_active = noisy_targets
            forcings_active = forcings
            static_active = static_features

        ocean_mask_active = None
        if ocean_mask is not None:
            if ocean_mask.ndim == 1:
                ocean_mask = ocean_mask.unsqueeze(0).expand(batch, -1)
            elif ocean_mask.ndim == 2 and ocean_mask.shape[0] == 1 and batch > 1:
                ocean_mask = ocean_mask.expand(batch, -1)
            ocean_mask_active = ocean_mask[:, active_idx] if use_compact_grid else ocean_mask

        x_list = [inputs_active, noisy_targets_active]
        if forcings_active is not None:
            x_list.append(forcings_active)
        if static_active is not None:
            x_list.append(static_active)
        x_concat = torch.cat(x_list, dim=-1)

        if self.physics_encoder is not None:
            phys_emb = self.physics_encoder(noisy_targets_active, ocean_mask=ocean_mask_active)
            x_concat = torch.cat([x_concat, phys_emb], dim=-1)

        grid_nodes = self.input_projector(x_concat)

        if self.noise_mlp is not None:
            w_noise = self.noise_mlp(noise_levels.view(-1, 1)).unsqueeze(1)
            grid_nodes = grid_nodes + w_noise

        grid_nodes = self._apply_open_boundary_router(
            grid_nodes=grid_nodes,
            noise_levels=noise_levels,
            boundary_context=boundary_context,
            active_idx=active_idx,
            use_compact_grid=use_compact_grid,
            ocean_mask_active=ocean_mask_active,
            physical_state=noisy_targets_active,
        )

        mesh_nodes = self.mesh_node_embedder.weight.unsqueeze(0).expand(batch, -1, -1)
        gm_feats = self.grid_mesh_edge_features.unsqueeze(0).expand(batch, -1, -1)
        m_feats = self.mesh_edge_features.unsqueeze(0).expand(batch, -1, -1)
        mg_feats = self.mesh_grid_edge_features.unsqueeze(0).expand(batch, -1, -1)

        gm_edge_weights, mg_edge_weights, mesh_mask, ocean_mask_bool = None, None, None, None
        if ocean_mask_active is not None:
            ocean_mask_bool = ocean_mask_active > 0.5
            senders_idx = self.grid_mesh_edges[0]
            gm_edge_weights = ocean_mask_bool[:, senders_idx].float()
            mesh_mask = self._compute_mesh_mask(ocean_mask_bool)
            mg_receivers_idx = self.mesh_grid_edges[1]
            mg_edge_weights = ocean_mask_bool[:, mg_receivers_idx].float()

        mesh_nodes, _ = self.grid_mesh_gnn(
            (grid_nodes, mesh_nodes),
            gm_feats,
            self.grid_mesh_edges[0],
            self.grid_mesh_edges[1],
            edge_weights=gm_edge_weights,
        )
        mesh_nodes = self.mesh_gnn(mesh_nodes, self.mesh_edges, m_feats, node_mask=mesh_mask)
        grid_update, _ = self.mesh_grid_gnn(
            (mesh_nodes, grid_nodes),
            mg_feats,
            self.mesh_grid_edges[0],
            self.mesh_grid_edges[1],
            edge_weights=mg_edge_weights,
        )

        output = self.output_projector(grid_update)
        output = self._apply_channelwise_output_blend(output)
        if ocean_mask_bool is not None:
            output = output * ocean_mask_bool.unsqueeze(-1).to(output.dtype)
        if use_compact_grid:
            dense_output = torch.zeros(batch, n_grid, output.shape[-1], device=output.device, dtype=output.dtype)
            dense_output[:, active_idx] = output
            output = dense_output
        return output
