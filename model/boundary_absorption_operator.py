from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import torch
import torch.nn as nn


VAR_LAYOUT = {
    "thetao": (0, 36),
    "so": (36, 72),
    "vo": (72, 108),
    "uo": (108, 144),
    "zos": (144, 145),
}
BOUNDARY_SIDES = ("north", "south", "west", "east")


@dataclass
class BoundaryAbsorptionConfig:
    enabled: bool = False
    mode: str = "none"
    distance_decay: dict[str, Any] = field(default_factory=dict)
    inflow_outflow: dict[str, Any] = field(default_factory=dict)
    velocity_tracer_nudging: dict[str, Any] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Optional[dict[str, Any]]) -> "BoundaryAbsorptionConfig":
        raw = dict(raw or {})
        return cls(
            enabled=bool(raw.get("enabled", False)),
            mode=str(raw.get("mode", "none")),
            distance_decay=dict(raw.get("distance_decay", {}) or {}),
            inflow_outflow=dict(raw.get("inflow_outflow", {}) or {}),
            velocity_tracer_nudging=dict(raw.get("velocity_tracer_nudging", {}) or {}),
            diagnostics=dict(raw.get("diagnostics", {}) or {}),
        )


def _as_node_mask(
    value: Optional[torch.Tensor],
    batch: int,
    nodes: int,
    device: torch.device,
    *,
    default: float,
) -> torch.Tensor:
    if value is None:
        return torch.full((batch, nodes), float(default), device=device)
    x = value.to(device=device, dtype=torch.float32)
    if x.ndim == 1:
        x = x.view(1, -1)
    if x.ndim == 2 and x.shape[0] == 1 and batch > 1:
        x = x.expand(batch, -1)
    if x.ndim != 2 or x.shape[0] != batch or x.shape[1] != nodes:
        return torch.full((batch, nodes), float(default), device=device)
    return x


def _channel_mean(state: torch.Tensor, name: str) -> torch.Tensor:
    start, end = VAR_LAYOUT[name]
    if state.shape[-1] < end:
        raise ValueError(f"physical_state has {state.shape[-1]} channels; {name} needs channel {end}")
    return state[..., start:end].mean(dim=-1)


class DistanceDecayedAlphaGate(nn.Module):
    """Distance-decayed alpha gate for suppressing unconstrained interior boundary use."""

    def __init__(
        self,
        tau: float = 0.15,
        learnable_tau: bool = False,
        per_variable_tau: bool = True,
        channel_count: int = 145,
        eps: float = 1e-4,
    ):
        super().__init__()
        self.per_variable_tau = bool(per_variable_tau)
        self.eps = float(eps)
        tau = max(float(tau), self.eps)
        size = int(channel_count) if self.per_variable_tau else 1
        init = torch.full((size,), torch.log(torch.expm1(torch.tensor(tau))).item(), dtype=torch.float32)
        if bool(learnable_tau):
            self.log_tau_unconstrained = nn.Parameter(init)
        else:
            self.register_buffer("log_tau_unconstrained", init)

    def tau(self) -> torch.Tensor:
        return torch.nn.functional.softplus(self.log_tau_unconstrained) + self.eps

    def forward(
        self,
        alpha_boundary: torch.Tensor,
        distance_to_boundary: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if alpha_boundary.ndim == 2:
            alpha_boundary = alpha_boundary.unsqueeze(-1)
        batch, nodes, channels = alpha_boundary.shape
        distance = _as_node_mask(distance_to_boundary, batch, nodes, alpha_boundary.device, default=0.0)
        distance = distance.clamp(0.0, 1.0).unsqueeze(-1)
        tau = self.tau().to(device=alpha_boundary.device, dtype=alpha_boundary.dtype)
        if tau.numel() == 1:
            tau = tau.view(1, 1, 1)
        else:
            if tau.numel() != channels:
                tau = tau.mean().view(1, 1, 1)
            else:
                tau = tau.view(1, 1, channels)
        weight = torch.exp(-distance / tau.clamp_min(self.eps))
        return alpha_boundary * weight, weight


class InflowOutflowBoundaryGate(nn.Module):
    """Boundary gate that distinguishes inflow from outflow using normal velocity."""

    def __init__(
        self,
        k: float = 5.0,
        lambda_in: float = 1.0,
        lambda_out: float = 0.2,
        weak_flow_threshold: float = 0.02,
    ):
        super().__init__()
        self.k = float(k)
        self.lambda_in = float(lambda_in)
        self.lambda_out = float(lambda_out)
        self.weak_flow_threshold = float(weak_flow_threshold)

    def _normal_velocity(
        self,
        physical_state: torch.Tensor,
        boundary_context: Optional[Dict[str, torch.Tensor]],
    ) -> Optional[torch.Tensor]:
        if physical_state is None:
            return None
        batch, nodes, _ = physical_state.shape
        device = physical_state.device
        uo = _channel_mean(physical_state, "uo")
        vo = _channel_mean(physical_state, "vo")
        side_vel = {
            "west": uo,
            "east": -uo,
            "south": vo,
            "north": -vo,
        }
        ctx = boundary_context or {}
        weighted = torch.zeros(batch, nodes, device=device, dtype=physical_state.dtype)
        denom = torch.zeros(batch, nodes, device=device, dtype=physical_state.dtype)
        for side in BOUNDARY_SIDES:
            weight = ctx.get(f"boundary_side_weight_{side}")
            mask = ctx.get(f"boundary_side_mask_{side}")
            side_w = _as_node_mask(weight, batch, nodes, device, default=0.0)
            if side_w.max().detach().item() == 0.0:
                side_w = _as_node_mask(mask, batch, nodes, device, default=0.0)
            weighted = weighted + side_w * side_vel[side]
            denom = denom + side_w
        if denom.max().detach().item() == 0.0:
            return None
        return weighted / denom.clamp_min(1e-6)

    def forward(
        self,
        alpha_boundary: torch.Tensor,
        physical_state: Optional[torch.Tensor],
        boundary_context: Optional[Dict[str, torch.Tensor]],
        boundary_near_mask: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if alpha_boundary.ndim == 2:
            alpha_boundary = alpha_boundary.unsqueeze(-1)
        batch, nodes, _ = alpha_boundary.shape
        normal_velocity = self._normal_velocity(physical_state, boundary_context)
        if normal_velocity is None:
            aux = {
                "inflow_gate": torch.zeros(batch, nodes, device=alpha_boundary.device),
                "outflow_gate": torch.zeros(batch, nodes, device=alpha_boundary.device),
                "fallback_used": torch.ones((), device=alpha_boundary.device),
            }
            return alpha_boundary, aux
        near = _as_node_mask(boundary_near_mask, batch, nodes, alpha_boundary.device, default=1.0).clamp(0.0, 1.0)
        g_in = torch.sigmoid(self.k * normal_velocity)
        weak = normal_velocity.abs() < self.weak_flow_threshold
        g_in = torch.where(weak, torch.full_like(g_in, 0.5), g_in)
        g_out = 1.0 - g_in
        multiplier = self.lambda_in * g_in + self.lambda_out * g_out
        multiplier = near * multiplier + (1.0 - near)
        aux = {
            "inflow_gate": g_in.detach(),
            "outflow_gate": g_out.detach(),
            "fallback_used": torch.zeros((), device=alpha_boundary.device),
        }
        return alpha_boundary * multiplier.unsqueeze(-1), aux


class VelocityTracerNudgingOperator(nn.Module):
    """Small trainable latent correction for velocity-tracer boundary transport."""

    def __init__(
        self,
        latent_size: int,
        gamma_init: float = 0.01,
        beta_thetao_init: float = 0.01,
        beta_so_init: float = 0.005,
        max_correction_norm: float = 0.05,
        tracer_mode: str = "thetao_so",
    ):
        super().__init__()
        self.gamma = nn.Parameter(torch.tensor(float(gamma_init), dtype=torch.float32))
        self.beta_thetao = nn.Parameter(torch.tensor(float(beta_thetao_init), dtype=torch.float32))
        self.beta_so = nn.Parameter(torch.tensor(float(beta_so_init), dtype=torch.float32))
        self.max_correction_norm = float(max_correction_norm)
        self.tracer_mode = str(tracer_mode)
        self.project = nn.Linear(2, int(latent_size), bias=False)
        with torch.no_grad():
            self.project.weight.zero_()

    def forward(
        self,
        mixed_latent: torch.Tensor,
        physical_state: Optional[torch.Tensor],
        boundary_context: Optional[Dict[str, torch.Tensor]],
        sponge_weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, bool]:
        if physical_state is None:
            return mixed_latent, torch.zeros((), device=mixed_latent.device), True
        try:
            thetao = _channel_mean(physical_state, "thetao")
            so = _channel_mean(physical_state, "so")
            uo = _channel_mean(physical_state, "uo")
            vo = _channel_mean(physical_state, "vo")
        except ValueError:
            return mixed_latent, torch.zeros((), device=mixed_latent.device), True
        ctx = boundary_context or {}
        batch, nodes = thetao.shape
        device = mixed_latent.device
        normal_velocity = torch.zeros(batch, nodes, device=device, dtype=mixed_latent.dtype)
        denom = torch.zeros(batch, nodes, device=device, dtype=mixed_latent.dtype)
        for side in BOUNDARY_SIDES:
            side_w = _as_node_mask(ctx.get(f"boundary_side_weight_{side}"), batch, nodes, device, default=0.0)
            if side == "west":
                vel = uo
            elif side == "east":
                vel = -uo
            elif side == "south":
                vel = vo
            else:
                vel = -vo
            normal_velocity = normal_velocity + side_w * vel
            denom = denom + side_w
        if denom.max().detach().item() == 0.0:
            return mixed_latent, torch.zeros((), device=mixed_latent.device), True
        normal_velocity = normal_velocity / denom.clamp_min(1e-6)
        thetao_proxy = self.beta_thetao * normal_velocity * (thetao - thetao.mean(dim=1, keepdim=True))
        so_proxy = self.beta_so * normal_velocity * (so - so.mean(dim=1, keepdim=True))
        if self.tracer_mode == "thetao_only":
            so_proxy = torch.zeros_like(so_proxy)
        elif self.tracer_mode == "so_only":
            thetao_proxy = torch.zeros_like(thetao_proxy)
        proxy = torch.stack([thetao_proxy, so_proxy], dim=-1)
        if sponge_weight.ndim == 3:
            sponge = sponge_weight.mean(dim=-1)
        else:
            sponge = sponge_weight
        correction = self.project(proxy) * sponge.clamp(0.0, 1.0).unsqueeze(-1) * self.gamma
        norm = correction.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        max_norm = torch.tensor(self.max_correction_norm, device=device, dtype=correction.dtype)
        correction = correction * torch.minimum(torch.ones_like(norm), max_norm / norm)
        correction_norm = correction.norm(dim=-1).mean()
        return mixed_latent + correction, correction_norm.detach(), False


class BoundaryAbsorptionOperator(nn.Module):
    """Switchable boundary absorption operator inserted after OB-MoC routing."""

    def __init__(self, latent_size: int, channel_count: int = 145, config: Optional[dict[str, Any]] = None):
        super().__init__()
        self.config = BoundaryAbsorptionConfig.from_dict(config)
        dd = self.config.distance_decay
        io = self.config.inflow_outflow
        vt = self.config.velocity_tracer_nudging
        self.distance_gate = DistanceDecayedAlphaGate(
            tau=float(dd.get("tau", 0.15)),
            learnable_tau=bool(dd.get("learnable_tau", False)),
            per_variable_tau=bool(dd.get("per_variable_tau", True)),
            channel_count=int(channel_count),
        )
        self.inflow_gate = InflowOutflowBoundaryGate(
            k=float(io.get("k", 5.0)),
            lambda_in=float(io.get("lambda_in", 1.0)),
            lambda_out=float(io.get("lambda_out", 0.2)),
            weak_flow_threshold=float(io.get("weak_flow_threshold", 0.02)),
        )
        self.tracer_nudging = VelocityTracerNudgingOperator(
            latent_size=int(latent_size),
            gamma_init=float(vt.get("gamma_init", 0.01)),
            beta_thetao_init=float(vt.get("beta_thetao_init", 0.01)),
            beta_so_init=float(vt.get("beta_so_init", 0.005)),
            max_correction_norm=float(vt.get("max_correction_norm", 0.05)),
            tracer_mode=str(vt.get("tracer_mode", "thetao_so")),
        )

    @property
    def enabled(self) -> bool:
        return bool(self.config.enabled) and str(self.config.mode).lower() not in {"", "none", "false"}

    def forward(
        self,
        mixed_latent: torch.Tensor,
        inner_latent: torch.Tensor,
        boundary_latent: torch.Tensor,
        alpha_by_channel: Optional[torch.Tensor],
        boundary_context: Optional[Dict[str, torch.Tensor]] = None,
        physical_state: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Dict[str, Any]]:
        aux: Dict[str, Any] = {
            "enabled": bool(self.enabled),
            "mode": str(self.config.mode),
            "alpha_raw_mean": 0.0,
            "alpha_eff_mean": 0.0,
            "sponge_weight_mean": 0.0,
            "inflow_gate_mean": 0.0,
            "outflow_gate_mean": 0.0,
            "tracer_correction_norm": 0.0,
            "fallback": "disabled",
        }
        if not self.enabled or alpha_by_channel is None:
            return mixed_latent, aux
        alpha_boundary = alpha_by_channel[..., 1].to(device=mixed_latent.device, dtype=mixed_latent.dtype)
        alpha_raw_node = alpha_boundary.mean(dim=-1, keepdim=True)
        alpha_eff = alpha_boundary
        sponge_weight = torch.ones_like(alpha_boundary)
        mode = str(self.config.mode).lower()
        ctx = boundary_context or {}
        if mode in {"distance_decay", "combined"}:
            alpha_eff, sponge_weight = self.distance_gate(alpha_eff, ctx.get("distance_to_boundary"))
        if mode in {"inflow_outflow", "combined"}:
            alpha_eff, io_aux = self.inflow_gate(
                alpha_eff,
                physical_state=physical_state,
                boundary_context=boundary_context,
                boundary_near_mask=ctx.get("boundary_near_mask"),
            )
            aux["inflow_gate_mean"] = float(io_aux["inflow_gate"].detach().mean().item())
            aux["outflow_gate_mean"] = float(io_aux["outflow_gate"].detach().mean().item())
            if bool(io_aux["fallback_used"].detach().item()):
                aux["fallback"] = "inflow_outflow_missing_velocity_or_side_masks"
        alpha_eff_node = alpha_eff.mean(dim=-1, keepdim=True)
        adjusted = mixed_latent + (alpha_eff_node - alpha_raw_node) * (boundary_latent - inner_latent)
        if mode in {"velocity_tracer_nudging", "combined"}:
            adjusted, corr_norm, fallback = self.tracer_nudging(
                adjusted,
                physical_state=physical_state,
                boundary_context=boundary_context,
                sponge_weight=sponge_weight,
            )
            aux["tracer_correction_norm"] = float(corr_norm.item())
            if fallback:
                aux["fallback"] = "velocity_tracer_missing_physical_state_or_side_masks"
        elif aux["fallback"] == "disabled":
            aux["fallback"] = "none"
        aux["alpha_raw_mean"] = float(alpha_raw_node.detach().mean().item())
        aux["alpha_eff_mean"] = float(alpha_eff_node.detach().mean().item())
        aux["sponge_weight_mean"] = float(sponge_weight.detach().mean().item())
        return adjusted, aux
