from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn


@dataclass
class OpenBoundaryRouterConfig:
    """Config for the Open-Boundary Context Router.

    The router is intentionally small. It learns a reliability mixture over two
    context sources: interior autoregressive dynamics and open-boundary context.
    """

    latent_size: int
    hidden_size: int = 128
    feature_hidden_size: int = 128
    group_embedding_size: int = 16
    var_layers: list[int] = field(default_factory=lambda: [36, 36, 36, 36, 1])
    target_variables: list[str] = field(default_factory=lambda: ["thetao", "so", "vo", "uo", "zos"])
    depth_bands: tuple[str, ...] = ("surface", "thermocline", "deep")
    initial_boundary_bias: float = -1.0
    residual_scale: float = 1.0
    channelwise_output_blend: bool = False
    output_blend_scale: float = 0.0
    boundary_context_mode: str = "global"
    boundary_adapter_mode: str = "none"
    boundary_adapter_hidden_size: int = 64
    boundary_adapter_residual_scale: float = 0.1
    learnable_variable_boundary_bias: bool = False
    dynamic_variable_boundary_gate: bool = False
    dynamic_variable_boundary_gate_hidden_size: int = 64
    dynamic_variable_boundary_gate_scale: float = 1.0
    boundary_absorption: dict[str, Any] = field(default_factory=dict)


def _identity_linear(linear: nn.Linear) -> None:
    with torch.no_grad():
        linear.weight.zero_()
        n = min(linear.weight.shape)
        linear.weight[:n, :n] = torch.eye(n, device=linear.weight.device, dtype=linear.weight.dtype)
        if linear.bias is not None:
            linear.bias.zero_()


def build_variable_depth_groups(
    target_variables: list[str],
    var_layers: list[int],
    depth_bands: tuple[str, ...] = ("surface", "thermocline", "deep"),
) -> tuple[list[str], torch.Tensor]:
    """Return interpretable variable/depth group names and channel counts."""

    names: list[str] = []
    counts: list[int] = []
    for var_name, layers in zip(target_variables, var_layers):
        layers = int(layers)
        if layers <= 1:
            names.append(f"{var_name}_surface")
            counts.append(1)
            continue
        splits = torch.linspace(0, layers, steps=len(depth_bands) + 1).round().long().tolist()
        for band_idx, band_name in enumerate(depth_bands):
            start = int(splits[band_idx])
            end = int(splits[band_idx + 1])
            if end <= start:
                continue
            names.append(f"{var_name}_{band_name}")
            counts.append(end - start)
    if not names:
        names = ["all"]
        counts = [1]
    return names, torch.tensor(counts, dtype=torch.float32)


class OpenBoundaryContextRouter(nn.Module):
    """Adaptive mixture over interior and open-boundary context latents.

    Inputs are node-level latent tensors. The router uses low-dimensional
    descriptors such as distance-to-boundary, halo mask, noise level and lead
    time to produce reliability weights:

        z = alpha_inner * z_inner + alpha_boundary * z_boundary

    The variable/depth groups contribute group-specific reliability biases. The
    mixed latent remains node-level for compatibility with the current OceanCast
    denoiser, while diagnostics retain variable/depth group weights.
    """

    def __init__(self, config: OpenBoundaryRouterConfig):
        super().__init__()
        self.config = config
        self.inner_source = nn.Linear(config.latent_size, config.latent_size, bias=False)
        self.boundary_source = nn.Linear(config.latent_size, config.latent_size, bias=False)
        _identity_linear(self.inner_source)
        _identity_linear(self.boundary_source)

        self.feature_mlp = nn.Sequential(
            nn.LazyLinear(config.feature_hidden_size),
            nn.SiLU(),
            nn.Linear(config.feature_hidden_size, config.feature_hidden_size),
            nn.SiLU(),
            nn.Linear(config.feature_hidden_size, 2),
        )

        group_names, group_counts = build_variable_depth_groups(
            list(config.target_variables),
            list(config.var_layers),
            tuple(config.depth_bands),
        )
        self.group_names = group_names
        group_counts_long = group_counts.long().clamp_min(1)
        self.group_embedding = nn.Embedding(len(group_names), config.group_embedding_size)
        self.group_head = nn.Sequential(
            nn.Linear(config.group_embedding_size, config.hidden_size),
            nn.SiLU(),
            nn.Linear(config.hidden_size, 2),
        )
        group_weights = group_counts / group_counts.sum().clamp_min(1.0)
        self.register_buffer("group_weights", group_weights.view(1, 1, -1, 1))
        channel_group_ids = torch.repeat_interleave(torch.arange(len(group_names), dtype=torch.long), group_counts_long)
        self.register_buffer("channel_group_ids", channel_group_ids, persistent=False)
        if bool(config.learnable_variable_boundary_bias):
            self.variable_boundary_bias = nn.Parameter(torch.zeros(len(group_names), dtype=torch.float32))
        else:
            self.register_parameter("variable_boundary_bias", None)
        if bool(config.dynamic_variable_boundary_gate):
            self.dynamic_variable_boundary_gate = nn.Sequential(
                nn.LayerNorm(config.latent_size),
                nn.Linear(config.latent_size, int(config.dynamic_variable_boundary_gate_hidden_size)),
                nn.SiLU(),
                nn.Linear(int(config.dynamic_variable_boundary_gate_hidden_size), len(group_names)),
            )
            last = self.dynamic_variable_boundary_gate[-1]
            if isinstance(last, nn.Linear):
                with torch.no_grad():
                    last.weight.zero_()
                    last.bias.zero_()
        else:
            self.dynamic_variable_boundary_gate = None

        self._init_router_bias(float(config.initial_boundary_bias))
        self.last_diagnostics: dict[str, Any] = {}

    def _init_router_bias(self, initial_boundary_bias: float) -> None:
        last = self.feature_mlp[-1]
        if isinstance(last, nn.Linear):
            with torch.no_grad():
                last.weight.zero_()
                last.bias.zero_()
                last.bias[1] = initial_boundary_bias

    @staticmethod
    def _as_node_feature(x: torch.Tensor, batch: int, nodes: int, device: torch.device) -> torch.Tensor:
        if x.ndim == 1:
            x = x.view(1, -1)
        if x.ndim == 2 and x.shape[0] == 1 and batch > 1:
            x = x.expand(batch, -1)
        if x.ndim == 2:
            x = x.unsqueeze(-1)
        if x.shape[0] != batch or x.shape[1] != nodes:
            raise ValueError(f"router feature shape mismatch: expected [{batch}, {nodes}, *], got {tuple(x.shape)}")
        return x.to(device=device, dtype=torch.float32)

    def forward(
        self,
        inner_latent: torch.Tensor,
        boundary_latent: torch.Tensor,
        router_features: torch.Tensor,
        force_inner: bool = False,
        fixed_alpha_boundary: float | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        if inner_latent.shape != boundary_latent.shape:
            raise ValueError(
                f"inner/boundary latent shape mismatch: {tuple(inner_latent.shape)} vs {tuple(boundary_latent.shape)}"
            )
        if inner_latent.ndim != 3:
            raise ValueError(f"expected latents [B, N, L], got {tuple(inner_latent.shape)}")

        if force_inner:
            alpha = torch.zeros(*inner_latent.shape[:2], 2, device=inner_latent.device, dtype=inner_latent.dtype)
            alpha[..., 0] = 1.0
            mixed = self.inner_source(inner_latent)
            diagnostics = {
                "alpha": alpha.detach(),
                "alpha_inner_mean": 1.0,
                "alpha_boundary_mean": 0.0,
                "group_names": self.group_names,
            }
            self.last_diagnostics = diagnostics
            return mixed, diagnostics

        if fixed_alpha_boundary is not None:
            batch, nodes = inner_latent.shape[:2]
            if torch.is_tensor(fixed_alpha_boundary):
                alpha_boundary = self._as_node_feature(
                    fixed_alpha_boundary,
                    batch=batch,
                    nodes=nodes,
                    device=inner_latent.device,
                ).squeeze(-1)
                alpha_boundary = alpha_boundary.to(dtype=inner_latent.dtype).clamp(0.0, 1.0)
            else:
                value = max(0.0, min(1.0, float(fixed_alpha_boundary)))
                alpha_boundary = torch.full(
                    (batch, nodes),
                    value,
                    device=inner_latent.device,
                    dtype=inner_latent.dtype,
                )
            alpha = torch.stack((1.0 - alpha_boundary, alpha_boundary), dim=-1)
            group_count = len(self.group_names)
            channel_count = int(self.channel_group_ids.numel())
            alpha_by_group = alpha.unsqueeze(2).expand(-1, -1, group_count, -1).contiguous()
            alpha_by_channel = alpha.unsqueeze(2).expand(-1, -1, channel_count, -1).contiguous()
            z_inner = self.inner_source(inner_latent)
            z_boundary = self.boundary_source(boundary_latent)
            mixed = alpha[..., :1] * z_inner + alpha[..., 1:2] * z_boundary
            diagnostics = {
                "alpha": alpha.detach(),
                "alpha_by_group": alpha_by_group.detach(),
                "alpha_by_channel": alpha_by_channel.detach(),
                "_alpha_by_channel_live": alpha_by_channel,
                "alpha_inner_mean": float(alpha[..., 0].detach().mean().item()),
                "alpha_boundary_mean": float(alpha[..., 1].detach().mean().item()),
                "alpha_boundary_channel_mean": float(alpha_by_channel[..., 1].detach().mean().item()),
                "fixed_alpha_boundary": float(alpha_boundary.detach().mean().item()),
                "group_names": self.group_names,
            }
            self.last_diagnostics = diagnostics
            return mixed, diagnostics

        base_logits = self.feature_mlp(router_features.float())  # [B, N, 2]
        group_ids = torch.arange(len(self.group_names), device=inner_latent.device)
        group_logits = self.group_head(self.group_embedding(group_ids)).view(1, 1, -1, 2)
        if self.variable_boundary_bias is not None:
            group_logits = group_logits.clone()
            group_logits[..., 1] = group_logits[..., 1] + self.variable_boundary_bias.view(1, 1, -1)
        dynamic_gate_logits = None
        if self.dynamic_variable_boundary_gate is not None:
            dynamic_gate_logits = self.dynamic_variable_boundary_gate(boundary_latent)
            dynamic_gate_scale = float(getattr(self.config, "dynamic_variable_boundary_gate_scale", 1.0))
            if dynamic_gate_scale != 1.0:
                dynamic_gate_logits = dynamic_gate_logits * dynamic_gate_scale
        logits = base_logits.unsqueeze(2) + group_logits
        if dynamic_gate_logits is not None:
            logits = logits.clone()
            logits[..., 1] = logits[..., 1] + dynamic_gate_logits
        alpha_by_group = torch.softmax(logits, dim=-1)
        alpha = (alpha_by_group * self.group_weights.to(alpha_by_group.device, alpha_by_group.dtype)).sum(dim=2)
        alpha_by_channel = alpha_by_group.index_select(
            2,
            self.channel_group_ids.to(device=alpha_by_group.device),
        )

        z_inner = self.inner_source(inner_latent)
        z_boundary = self.boundary_source(boundary_latent)
        mixed = alpha[..., :1] * z_inner + alpha[..., 1:2] * z_boundary

        diagnostics = {
            "alpha": alpha.detach(),
            "alpha_by_group": alpha_by_group.detach(),
            "alpha_by_channel": alpha_by_channel.detach(),
            "_alpha_by_channel_live": alpha_by_channel,
            "alpha_inner_mean": float(alpha[..., 0].detach().mean().item()),
            "alpha_boundary_mean": float(alpha[..., 1].detach().mean().item()),
            "alpha_boundary_channel_mean": float(alpha_by_channel[..., 1].detach().mean().item()),
            "group_names": self.group_names,
        }
        if self.variable_boundary_bias is not None:
            diagnostics["variable_boundary_bias"] = [
                float(v) for v in self.variable_boundary_bias.detach().cpu().tolist()
            ]
        if dynamic_gate_logits is not None:
            gate_detached = dynamic_gate_logits.detach()
            diagnostics["dynamic_variable_boundary_gate_mean"] = float(gate_detached.mean().item())
            diagnostics["dynamic_variable_boundary_gate_abs_mean"] = float(gate_detached.abs().mean().item())
            diagnostics["dynamic_variable_boundary_gate_by_group"] = [
                float(v) for v in gate_detached.mean(dim=(0, 1)).cpu().tolist()
            ]
        self.last_diagnostics = diagnostics
        return mixed, diagnostics
