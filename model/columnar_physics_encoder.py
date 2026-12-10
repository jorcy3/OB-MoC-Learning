

# Copyright 2024 OceanCast Project.
# Columnar Physics Encoder (ONNX / torch.export friendly version)
# [Change]: Remove data-dependent gather/scatter path to make export stable.
#           Compute dense embedding for all nodes, then mask land nodes to zero.

import torch
import torch.nn as nn
from typing import List, Optional



# Purpose: Encapsulate the logic for columnar physics encoder.
# Context: This class belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep its stored state and public methods aligned with the surrounding flow.
# Contract: The interface is defined by the class body below.

class ColumnarPhysicsEncoder(nn.Module):

    # Purpose: Initialize instance state and wire the dependencies required by this object.
    # Context: This method belongs to ColumnarPhysicsEncoder and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def __init__(
        self,
        var_layers: List[int],  # e.g. [36, 36, 36, 36, 1]
        latent_size: int = 512,
        dropout: float = 0.0
    ):
        super().__init__()

        self.full_var_layers = var_layers
        self.latent_size = latent_size

        # Identify 3D variables
        self.phys_layers_indices = [i for i, l in enumerate(var_layers) if l > 1]
        self.phys_layers_depths = [var_layers[i] for i in self.phys_layers_indices]

        self.num_levels = self.phys_layers_depths[0] if self.phys_layers_depths else 0
        self.num_3d_vars = len(self.phys_layers_indices)

        # Zero-Overhead Check
        if self.num_3d_vars == 0:
            print("[PhysicsEncoder] Warning: No 3D variables found. Zero-overhead mode.")
            self.encoder_mlp = None
            return

        if any(l != self.num_levels for l in self.phys_layers_depths):
            raise ValueError(
                "[PhysicsEncoder] Mixed vertical levels detected. Only uniform levels supported."
            )

        # Input dimension: 36 levels * 4 vars = 144
        self.flat_input_dim = self.num_levels * self.num_3d_vars

        self.encoder_mlp = nn.Sequential(
            nn.Linear(self.flat_input_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(512, latent_size),
            nn.LayerNorm(latent_size),
            nn.GELU()
        )


    # Purpose: Run the logic associated with this symbol.
    # Context: This method belongs to ColumnarPhysicsEncoder and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def forward(
        self,
        x_targets: torch.Tensor,
        ocean_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            x_targets: [B, N, C_targets]
            ocean_mask: [B, N] or [B, N, 1] boolean/float mask (1=Ocean, 0=Land)

        Returns:
            phys_emb: [B, N, latent_size] (Zero on land)
        """
        B, N, _ = x_targets.shape
        device = x_targets.device

        # Zero-overhead path
        if self.encoder_mlp is None:
            return torch.zeros(B, N, self.latent_size, device=device)

        # --- Robust Slicing (Extract 3D vars only) ---
        extracted_chunks = []
        current_offset = 0
        for depth in self.full_var_layers:
            if depth > 1:
                chunk = x_targets[:, :, current_offset: current_offset + depth]  # [B, N, depth]
                extracted_chunks.append(chunk)
            current_offset += depth

        # [B, N, flat_input_dim], e.g. [B, N, 144]
        x_flat_col = torch.cat(extracted_chunks, dim=-1)

        # --- ONNX / torch.export friendly path ---
        # Process all nodes densely, then zero-out land points with mask.
        out = self.encoder_mlp(x_flat_col)  # [B, N, latent_size]

        if ocean_mask is not None:
            if ocean_mask.ndim == 3:
                ocean_mask = ocean_mask.squeeze(-1)

            if ocean_mask.dtype != torch.bool:
                mask_bool = (ocean_mask > 0.5)
            else:
                mask_bool = ocean_mask

            out = out * mask_bool.unsqueeze(-1).to(out.dtype)

        return out
