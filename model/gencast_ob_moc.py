from __future__ import annotations

from typing import Dict, Optional

import torch

from .boundary_context_router import OpenBoundaryRouterConfig
from .denoiser_ob_moc import OpenBoundaryMoCDenoiser
from .denoiser_pytorch import DenoiserArchitectureConfig, NoiseEncoderConfig
from .gencast_pytorch import GenCast


class OpenBoundaryMoCGenCast(GenCast):
    """GenCast wrapper that passes open-boundary context into the denoiser."""

    def __init__(
        self,
        denoiser_config: DenoiserArchitectureConfig,
        noise_encoder_config: Optional[NoiseEncoderConfig] = None,
        router_config: Optional[OpenBoundaryRouterConfig] = None,
        *args,
        **kwargs,
    ):
        super().__init__(
            denoiser_config=denoiser_config,
            noise_encoder_config=noise_encoder_config,
            *args,
            **kwargs,
        )
        self.denoiser = OpenBoundaryMoCDenoiser(
            config=denoiser_config,
            noise_encoder_config=noise_encoder_config,
            router_config=router_config,
        )
        self._active_boundary_context: Optional[Dict[str, torch.Tensor]] = None

    def _preconditioned_denoiser(
        self,
        inputs,
        noisy_targets,
        noise_levels,
        forcings=None,
        static_features=None,
        input_coords=None,
        ocean_mask=None,
        boundary_context: Optional[Dict[str, torch.Tensor]] = None,
    ):
        ndim = noisy_targets.ndim
        if ndim == 4:
            sigma_view = noise_levels.view(-1, 1, 1, 1)
        elif ndim == 3:
            sigma_view = noise_levels.view(-1, 1, 1)
        else:
            sigma_view = noise_levels

        c_in = self._c_in(sigma_view)
        c_out = self._c_out(sigma_view)
        c_skip = self._c_skip(sigma_view)
        active_context = boundary_context if boundary_context is not None else self._active_boundary_context

        raw_out = self.denoiser(
            inputs,
            noisy_targets * c_in,
            noise_levels,
            forcings,
            static_features,
            input_coords=input_coords,
            ocean_mask=ocean_mask,
            boundary_context=active_context,
        )

        if ocean_mask is not None:
            if ocean_mask.ndim == 2 and raw_out.ndim == 3:
                raw_out = raw_out * ocean_mask.unsqueeze(-1)
            elif ocean_mask.ndim == 4 and raw_out.ndim == 4:
                raw_out = raw_out * ocean_mask

        return raw_out * c_out + noisy_targets * c_skip

    def loss(self, *args, boundary_context: Optional[Dict[str, torch.Tensor]] = None, **kwargs):
        previous = self._active_boundary_context
        self._active_boundary_context = boundary_context
        try:
            return super().loss(*args, **kwargs)
        finally:
            self._active_boundary_context = previous

    @torch.no_grad()
    def sample(self, *args, boundary_context: Optional[Dict[str, torch.Tensor]] = None, **kwargs):
        previous = self._active_boundary_context
        self._active_boundary_context = boundary_context
        try:
            return super().sample(*args, **kwargs)
        finally:
            self._active_boundary_context = previous
