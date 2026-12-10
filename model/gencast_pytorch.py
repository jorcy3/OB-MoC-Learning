

# Copyright 2024 OceanCast Project.
# GenCast Main Model
# Fix P0: Removed dangerous ocean_mask deduction from residuals. Mask is now MANDATORY.
# Fix P0: Loss weighting logic is strictly per-sample (Reduce->Weight->Mean).
# Fix P1: Explicit grid_shape passed to SphericalHarmonicsNoise.

import torch
import torch.nn as nn
import math
from dataclasses import dataclass
from typing import Optional, Tuple, Dict, Sequence, Union, List

from .denoiser_pytorch import Denoiser, DenoiserArchitectureConfig, NoiseEncoderConfig

# --- Scheme A Configs (Conservative Stable) ---

# Purpose: Encapsulate the logic for sampler config.
# Context: This class belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep its stored state and public methods aligned with the surrounding flow.
# Contract: The interface is defined by the class body below.

@dataclass
class SamplerConfig:
    max_noise_level: float = 1.25      
    min_noise_level: float = 0.01      
    num_noise_levels: int = 20         
    rho: float = 14.0                  
    stochastic_churn_rate: float = 0.0 
    churn_min_noise_level: float = 0.75
    churn_max_noise_level: float = float('inf')
    noise_level_inflation_factor: float = 1.05


# Purpose: Encapsulate the logic for noise config.
# Context: This class belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep its stored state and public methods aligned with the surrounding flow.
# Contract: The interface is defined by the class body below.

@dataclass
class NoiseConfig:
    training_noise_level_rho: float = 14.0 
    training_max_noise_level: float = 1.25
    training_min_noise_level: float = 0.01


# Purpose: Encapsulate the logic for task config.
# Context: This class belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep its stored state and public methods aligned with the surrounding flow.
# Contract: The interface is defined by the class body below.

@dataclass
class TaskConfig:
    target_variables: Sequence[str] = ('thetao', 'so', 'zos', 'uo', 'vo')
    input_variables: Sequence[str] = tuple()


# Purpose: Encapsulate the logic for spherical harmonics noise.
# Context: This class belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep its stored state and public methods aligned with the surrounding flow.
# Contract: The interface is defined by the class body below.

class SphericalHarmonicsNoise(nn.Module):

    # Purpose: Initialize instance state and wire the dependencies required by this object.
    # Context: This method belongs to SphericalHarmonicsNoise and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def __init__(self):
        super().__init__()
        

    # Purpose: Run the logic associated with this symbol.
    # Context: This method belongs to SphericalHarmonicsNoise and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def forward(self, template_tensor: torch.Tensor, lat: torch.Tensor, shape_hint: Optional[Tuple[int, int]] = None) -> torch.Tensor:
        noise = torch.randn_like(template_tensor)
        if lat is None: return noise
        device = template_tensor.device
        
        # [P1 Fix] Robust Shape Inference
        if shape_hint is None:
            # If explicit shape not provided, risky to guess. Return white noise to be safe.
            return noise 
            
        H, W = shape_hint
        B, N, C = template_tensor.shape
        
        # Sanity check geometry
        if H * W != N:
            return noise
            
        # Ensure lat matches H
        if lat.numel() != H:
            return noise
            
        # Reshape to [B, C, H, W] for FFT
        noise_reshaped = noise.permute(0, 2, 1).view(B, C, H, W)
        
        noise_f = torch.fft.rfft(noise_reshaped, dim=-1, norm="ortho")
        k = torch.arange(noise_f.shape[-1], device=device).float()
        
        lat_rad = torch.deg2rad(lat.view(-1)).to(device)
        cos_lat = torch.cos(lat_rad).abs()
        cos_lat = torch.clamp(cos_lat, min=0.05)
        
        k_max_equator = (W / 2)
        k_cutoff = k_max_equator * cos_lat.view(-1, 1)
        
        mask = (k.view(1, -1) <= k_cutoff).float()
        while mask.ndim < noise_f.ndim: mask = mask.unsqueeze(0)
        
        noise_filtered = torch.fft.irfft(noise_f * mask, n=W, dim=-1, norm="ortho")
        
        scale_factor = 1.0 / torch.sqrt(cos_lat)
        scale_factor = scale_factor.view(1, 1, H, 1)
        
        final_noise = noise_filtered * scale_factor
        
        # Flatten back: [B, N, C]
        return final_noise.contiguous().view(B, C, -1).permute(0, 2, 1)


# Purpose: Encapsulate the logic for gen cast.
# Context: This class belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep its stored state and public methods aligned with the surrounding flow.
# Contract: The interface is defined by the class body below.

class GenCast(nn.Module):

    # Purpose: Initialize instance state and wire the dependencies required by this object.
    # Context: This method belongs to GenCast and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def __init__(
        self,
        denoiser_config: DenoiserArchitectureConfig,
        noise_encoder_config: Optional[NoiseEncoderConfig] = None,
        task_config: TaskConfig = TaskConfig(),
        noise_config: NoiseConfig = NoiseConfig(),
        sampler_config: SamplerConfig = SamplerConfig(),
        per_variable_weights: Optional[Dict[str, float]] = None,
        residual_modeling: bool = False,
        residual_scale: Union[float, List[float]] = 1.0,
        var_layers: List[int] = []
    ):
        super().__init__()
        self.denoiser = Denoiser(denoiser_config, noise_encoder_config)
        self.task_config = task_config
        self.noise_config = noise_config
        self.sampler_config = sampler_config
        self.residual_modeling = residual_modeling
        self.var_layers = var_layers
        self.noise_generator = SphericalHarmonicsNoise()
        
        weights_dict = per_variable_weights if per_variable_weights else {
            'thetao': 1.0, 'so': 1.0, 'zos': 0.1, 'uo': 1.0, 'vo': 1.0
        }
        if self.var_layers:
            w_list = []
            for name, layers in zip(task_config.target_variables, self.var_layers):
                w = weights_dict.get(name, 1.0)
                w_list.extend([w] * layers)
            self.register_buffer('channel_weights', torch.tensor(w_list).float().view(1, 1, -1))
        else:
            self.register_buffer('channel_weights', torch.tensor(1.0))
        
        if self.residual_modeling:
            if isinstance(residual_scale, list):
                scale_list = []
                for s, l in zip(residual_scale, var_layers):
                    scale_list.extend([s] * l)
                self.register_buffer('residual_scale', torch.tensor(scale_list).float().view(1, 1, -1))
            else:
                self.register_buffer('residual_scale', torch.tensor(float(residual_scale)))
        else:
            self.register_buffer('residual_scale', torch.tensor(1.0))

    def forward(self, *args, **kwargs):
        return self.loss(*args, **kwargs)


    # Purpose: Handle the logic for c in.
    # Context: This method belongs to GenCast and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def _c_in(self, sigma): return (sigma.pow(2) + 1).rsqrt()

    # Purpose: Handle the logic for c out.
    # Context: This method belongs to GenCast and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def _c_out(self, sigma): return sigma * (sigma.pow(2) + 1).rsqrt()

    # Purpose: Handle the logic for c skip.
    # Context: This method belongs to GenCast and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def _c_skip(self, sigma): return 1.0 / (sigma.pow(2) + 1)

    # Purpose: Handle the logic for loss weighting.
    # Context: This method belongs to GenCast and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def _loss_weighting(self, sigma): return self._c_out(sigma).pow(-2)


    # Purpose: Handle the logic for preconditioned denoiser.
    # Context: This method belongs to GenCast and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def _preconditioned_denoiser(self, inputs, noisy_targets, noise_levels, forcings=None, static_features=None, input_coords=None, ocean_mask=None):
        ndim = noisy_targets.ndim
        if ndim == 4: sigma_view = noise_levels.view(-1, 1, 1, 1)
        elif ndim == 3: sigma_view = noise_levels.view(-1, 1, 1)
        else: sigma_view = noise_levels
        
        c_in = self._c_in(sigma_view)
        c_out = self._c_out(sigma_view)
        c_skip = self._c_skip(sigma_view)
        
        raw_out = self.denoiser(
            inputs, 
            noisy_targets * c_in, 
            noise_levels, 
            forcings, 
            static_features,
            input_coords=input_coords,
            ocean_mask=ocean_mask
        )
        
        # Ensure raw output from denoiser is masked (redundancy for safety)
        if ocean_mask is not None:
            if ocean_mask.ndim == 2 and raw_out.ndim == 3:
                 raw_out = raw_out * ocean_mask.unsqueeze(-1)
            elif ocean_mask.ndim == 4 and raw_out.ndim == 4:
                 raw_out = raw_out * ocean_mask

        return raw_out * c_out + noisy_targets * c_skip


    # Purpose: Handle the logic for loss.
    # Context: This method belongs to GenCast and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def loss(self, inputs, targets, forcings=None, static_features=None, lat_weights=None, lat=None, input_coords=None, prev_state=None, ocean_mask=None, grid_shape=None):
        """
        Args:
            ocean_mask: [B, N] or [B, N, 1] Flat mask. MANDATORY.
            grid_shape: (H, W) Tuple. MANDATORY for Spherical Noise.
        """
        B = inputs.shape[0]
        device = inputs.device
        
        # [P0 Fix] Strict Mandatory Ocean Mask
        # Deducing mask from targets (residuals) is WRONG because ocean residual can be 0.
        if ocean_mask is None:
            raise ValueError("GenCast Error: `ocean_mask` must be provided explicitly. Automatic deduction from residuals is unsafe.")

        if self.residual_modeling:
            if prev_state is None:
                raise ValueError("GenCast Error: `prev_state` is required for residual modeling!")
            training_target = (targets - prev_state) * self.residual_scale
        else:
            training_target = targets
        
        # Noise Sampling
        rho = self.noise_config.training_noise_level_rho
        min_val = self.noise_config.training_min_noise_level
        max_val = self.noise_config.training_max_noise_level
        u = torch.rand(B, device=device)
        sigma = (min_val**(1/rho) + u * (max_val**(1/rho) - min_val**(1/rho)))**rho # [B]
        
        # [P1 Fix] Explicit Shape Hint
        shape_hint = grid_shape 
        if shape_hint is None and lat is not None and lat.ndim == 1:
             shape_hint = (lat.shape[0], targets.shape[1] // lat.shape[0])

        noise = self.noise_generator(training_target, lat, shape_hint=shape_hint)
        
        if training_target.ndim == 4: sigma_view = sigma.view(-1, 1, 1, 1)
        else: sigma_view = sigma.view(-1, 1, 1)
            
        noisy_targets = training_target + noise * sigma_view
        
        pred = self._preconditioned_denoiser(
            inputs, noisy_targets, sigma, forcings, static_features, 
            input_coords=input_coords, ocean_mask=ocean_mask
        )
        
        # --- Loss Calculation [P0.1 Fix: Per-Sample Weighting] ---
        # Float32 Cast
        pred_f32 = pred.float()
        target_f32 = training_target.float()
        
        # Squared Error
        sq_err = (pred_f32 - target_f32).pow(2) 
        sq_err = sq_err * self.channel_weights.float() 
        if lat_weights is not None:
            sq_err = sq_err * lat_weights.float()

        # Reduce to [B] (Per-sample Loss)
        # Assuming [B, N, C]
        loss_per_sample = sq_err.mean(dim=(1, 2)) 
        
        # Weighting [B]
        w = self._loss_weighting(sigma).float()
        
        # Global Mean
        final_loss = (loss_per_sample * w).mean()
        
        # Reconstruction
        if self.residual_modeling:
            final_pred_state = (pred / self.residual_scale) + prev_state
        else:
            final_pred_state = pred
        
        if ocean_mask.ndim == 2:
             final_pred_state = final_pred_state * ocean_mask.unsqueeze(-1)

        return final_loss, {"loss": final_loss.item(), "sigma_mean": sigma.mean().item()}, final_pred_state


    # Purpose: Sample the logic associated with this symbol.
    # Context: This method belongs to GenCast and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    @torch.no_grad()
    def sample(self, inputs, targets_template, prev_state=None, forcings=None, static_features=None, verbose=False, lat=None, input_coords=None, ocean_mask=None, grid_shape=None):
        if self.sampler_config is None: raise ValueError('Sampler config missing.')
        if self.residual_modeling and prev_state is None:
             raise ValueError("GenCast Sampler Error: `prev_state` is required for residual reconstruction!")
        
        # [P0 Fix] Strict Mandatory Mask
        if ocean_mask is None:
             raise ValueError("GenCast Sampler Error: `ocean_mask` is required explicitly.")

        B, device = inputs.shape[0], inputs.device
        
        num_steps = self.sampler_config.num_noise_levels
        step_indices = torch.arange(num_steps, device=device, dtype=torch.float32)
        rho = self.sampler_config.rho
        max_n = self.sampler_config.max_noise_level
        min_n = self.sampler_config.min_noise_level
        
        t_steps = (max_n**(1/rho) + step_indices / (num_steps - 1) * (min_n**(1/rho) - max_n**(1/rho)))**rho
        t_steps = torch.cat([t_steps, torch.zeros(1, device=device)])

        shape_hint = grid_shape
        if shape_hint is None and lat is not None and lat.ndim == 1:
             shape_hint = (lat.shape[0], targets_template.shape[1] // lat.shape[0])

        x_next = self.noise_generator(targets_template, lat, shape_hint=shape_hint) * max_n
        
        for i in range(num_steps):
            t_cur, t_next = t_steps[i], t_steps[i+1]
            
            gamma = 0.0
            if self.sampler_config.stochastic_churn_rate > 0 and \
               self.sampler_config.churn_min_noise_level <= t_cur <= self.sampler_config.churn_max_noise_level:
                gamma = min(self.sampler_config.stochastic_churn_rate / num_steps, math.sqrt(2) - 1)
            
            t_hat = t_cur * (1 + gamma)
            x_hat = x_next
            if gamma > 0:
                eps = self.noise_generator(x_next, lat, shape_hint=shape_hint)
                S_noise = self.sampler_config.noise_level_inflation_factor
                x_hat = x_next + eps * S_noise * (t_hat**2 - t_cur**2).sqrt()
            
            t_hat_batch = torch.full((B,), t_hat, device=device)
            t_next_batch = torch.full((B,), t_next, device=device)
            
            denoised = self._preconditioned_denoiser(
                inputs, x_hat, t_hat_batch, forcings, static_features, 
                input_coords=input_coords, ocean_mask=ocean_mask
            )
            d_cur = (x_hat - denoised) / t_hat
            x_next = x_hat + (t_next - t_hat) * d_cur
            
            if i < num_steps - 1 and t_next > 0:
                denoised_2 = self._preconditioned_denoiser(
                    inputs, x_next, t_next_batch, forcings, static_features, 
                    input_coords=input_coords, ocean_mask=ocean_mask
                )
                d_prime = (x_next - denoised_2) / t_next
                x_next = x_hat + (t_next - t_hat) * (0.5 * d_cur + 0.5 * d_prime)
            
            if verbose: print(f"Step {i+1}/{num_steps}, sigma={t_cur.item():.4f}")
            
        if self.residual_modeling:
            final = (x_next / self.residual_scale) + prev_state
        else:
            final = x_next
        
        if ocean_mask.ndim == 2:
             final = final * ocean_mask.unsqueeze(-1)
        
        return final
