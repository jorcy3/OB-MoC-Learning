

# Copyright 2024 OceanCast Project.
# Denoiser Architecture (V7 Injection + Masking)
# [Update]: Passes `ocean_mask` to Physics Encoder for efficient computation.

import torch
import torch.nn as nn
from typing import Dict, Optional, Tuple, List
from dataclasses import dataclass, field

from .deep_typed_graph_net_pytorch import DeepTypedGraphNet
from .sparse_transformer_pytorch import SparseTransformer
from .mlp_pytorch import MLP
from .grid_mesh_connectivity_pytorch import GridMeshConnectivity
from .columnar_physics_encoder import ColumnarPhysicsEncoder


# Purpose: Encapsulate the logic for denoiser architecture config.
# Context: This class belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep its stored state and public methods aligned with the surrounding flow.
# Review: Keep existing callers, artifact paths, and shape assumptions aligned when editing.
# Contract: The interface is defined by the class body below.

@dataclass
class DenoiserArchitectureConfig:
    mesh_size: int = 5
    latent_size: int = 512
    hidden_layers: int = 2
    node_output_size: int = 7
    num_grid_mesh_blocks: int = 1
    num_mesh_blocks: int = 4
    num_mesh_grid_blocks: int = 1
    var_layers: List[int] = field(default_factory=lambda: [36, 36, 36, 36, 1])
    regional_mesh: bool = True
    mesh_halo_rings: int = 2
    use_ocean_grid: bool = True


# Purpose: Encapsulate the logic for noise encoder config.
# Context: This class belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep its stored state and public methods aligned with the surrounding flow.
# Review: Keep existing callers, artifact paths, and shape assumptions aligned when editing.
# Contract: The interface is defined by the class body below.

@dataclass
class NoiseEncoderConfig:
    input_size: int = 1
    hidden_size: int = 256
    output_size: int = 256
    num_layers: int = 2


# Purpose: Encapsulate the logic for denoiser.
# Context: This class belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep its stored state and public methods aligned with the surrounding flow.
# Review: Keep existing callers, artifact paths, and shape assumptions aligned when editing.
# Contract: The interface is defined by the class body below.

class Denoiser(nn.Module):

    # Purpose: Initialize instance state and wire the dependencies required by this object.
    # Context: This method belongs to Denoiser and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def __init__(
        self,
        config: DenoiserArchitectureConfig,
        noise_encoder_config: Optional[NoiseEncoderConfig] = None
    ):
        super().__init__()
        self.config = config
        
        print(f"[Denoiser] Initializing Injection Architecture with Physics Config: {config.var_layers}")
        
        self.grid_mesh_connectivity = GridMeshConnectivity(
            mesh_size=config.mesh_size,
            regional_mesh=config.regional_mesh,
            mesh_halo_rings=config.mesh_halo_rings,
            use_ocean_grid=config.use_ocean_grid,
        )
        self.num_mesh_nodes = 10 * (4 ** config.mesh_size) + 2
        
        self.mesh_node_embedder = nn.Embedding(self.num_mesh_nodes, config.latent_size)
        
        self.grid_mesh_gnn = DeepTypedGraphNet(
            input_node_size=config.latent_size,
            input_edge_size=4,
            hidden_size=config.latent_size,
            output_size=config.latent_size,
            num_blocks=config.num_grid_mesh_blocks,
            hidden_layers=config.hidden_layers
        )
        
        self.mesh_gnn = SparseTransformer(
            input_node_size=config.latent_size,
            input_edge_size=4,
            hidden_size=config.latent_size,
            num_layers=config.num_mesh_blocks,
            num_heads=8,
            dropout=0.0
        )
        
        self.mesh_grid_gnn = DeepTypedGraphNet(
            input_node_size=config.latent_size,
            input_edge_size=4,
            hidden_size=config.latent_size,
            output_size=config.latent_size,
            num_blocks=config.num_mesh_grid_blocks,
            hidden_layers=config.hidden_layers
        )
        
        # --- Feature Injection Strategy ---
        has_3d_vars = any(l > 1 for l in config.var_layers)
        if has_3d_vars:
            self.physics_encoder = ColumnarPhysicsEncoder(
                var_layers=config.var_layers,
                latent_size=config.latent_size 
            )
        else:
            self.physics_encoder = None
        
        self.input_projector = nn.LazyLinear(config.latent_size)
        
        if noise_encoder_config is not None:
             self.noise_mlp = MLP(
                input_size=1,
                hidden_size=noise_encoder_config.hidden_size,
                output_size=config.latent_size,
                num_layers=noise_encoder_config.num_layers
             )
        else:
            self.noise_mlp = None

        self.output_projector = nn.Linear(config.latent_size, config.node_output_size)
        self._init_buffer_placeholders()
        self.is_initialized = False


    # Purpose: Initialize buffer placeholders.
    # Context: This method belongs to Denoiser and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def _init_buffer_placeholders(self):
        for name in ['grid_mesh_edges', 'mesh_edges', 'mesh_grid_edges']:
            self.register_buffer(name, torch.zeros(2, 0, dtype=torch.long))
        for name in ['grid_mesh_edge_features', 'mesh_edge_features', 'mesh_grid_edge_features']:
            self.register_buffer(name, torch.zeros(0, 4))
        self.register_buffer('mesh_pos', torch.zeros(self.num_mesh_nodes, 3))
        self.register_buffer('active_grid_indices', torch.zeros(0, dtype=torch.long))
        self.register_buffer('full_grid_shape', torch.zeros(2, dtype=torch.long))


    # Purpose: Handle the logic for maybe init.
    # Context: This method belongs to Denoiser and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def _maybe_init(self, lat_grid, lon_grid, device, grid_mask=None):
        if self.is_initialized: return
        
        (gm_edges, m_edges, mg_edges, gm_feats, m_feats, mg_feats, mesh_pos, active_grid_indices, full_grid_shape) = \
            self.grid_mesh_connectivity.build_all(lat_grid, lon_grid, device, grid_mask=grid_mask)
        if int(mesh_pos.shape[0]) != int(self.num_mesh_nodes):
            self.num_mesh_nodes = int(mesh_pos.shape[0])
            self.mesh_node_embedder = nn.Embedding(self.num_mesh_nodes, self.config.latent_size).to(device)
        
        buffers_to_update = {
            'grid_mesh_edges': gm_edges, 'mesh_edges': m_edges, 'mesh_grid_edges': mg_edges,
            'grid_mesh_edge_features': gm_feats, 'mesh_edge_features': m_feats, 
            'mesh_grid_edge_features': mg_feats, 'mesh_pos': mesh_pos,
            'active_grid_indices': active_grid_indices,
            'full_grid_shape': full_grid_shape,
        }
        for name, tensor in buffers_to_update.items():
            if name in self._buffers: del self._buffers[name]
            self.register_buffer(name, tensor)
        
        self.mesh_node_embedder = self.mesh_node_embedder.to(device)
        self.is_initialized = True


    # Purpose: Compute mesh mask.
    # Context: This method belongs to Denoiser and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def _compute_mesh_mask(self, ocean_mask_grid_bool: torch.Tensor) -> torch.Tensor:
        """
        ONNX-friendly mesh mask construction.
        Use one_hot + matmul instead of index_add_ to avoid ONNX export failure
        when mesh_indices contains duplicated values.
        """
        if ocean_mask_grid_bool.dtype != torch.bool:
            ocean_mask_grid_bool = (ocean_mask_grid_bool > 0.5)

        mesh_indices = self.grid_mesh_edges[1]   # [E]
        grid_indices = self.grid_mesh_edges[0]   # [E], local active-grid ids

        # [B, E]
        edge_active = ocean_mask_grid_bool[:, grid_indices].to(torch.float32)

        # [E, M]
        edge_to_mesh = torch.nn.functional.one_hot(
            mesh_indices, num_classes=self.num_mesh_nodes
        ).to(edge_active.dtype)

        # [B, E] @ [E, M] -> [B, M]
        mesh_activity = edge_active @ edge_to_mesh

        return mesh_activity > 0.0

    # Purpose: Run the logic associated with this symbol.
    # Context: This method belongs to Denoiser and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def forward(
        self, 
        inputs: torch.Tensor,
        noisy_targets: torch.Tensor, 
        noise_levels: torch.Tensor,
        forcings: Optional[torch.Tensor] = None,
        static_features: Optional[torch.Tensor] = None,
        input_coords: Optional[Dict] = None,
        ocean_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        
        B, N_grid, _ = inputs.shape
        active_idx = self.active_grid_indices
        use_compact_grid = active_idx.numel() > 0 and active_idx.numel() != N_grid
        if active_idx.numel() == 0:
            active_idx = torch.arange(N_grid, device=inputs.device)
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
                ocean_mask = ocean_mask.unsqueeze(0).expand(B, -1)
            elif ocean_mask.ndim == 2 and ocean_mask.shape[0] == 1 and B > 1:
                ocean_mask = ocean_mask.expand(B, -1)
            ocean_mask_active = ocean_mask[:, active_idx] if use_compact_grid else ocean_mask

        x_list = [inputs_active, noisy_targets_active]
        if forcings_active is not None: x_list.append(forcings_active)
        if static_active is not None: x_list.append(static_active)
        
        x_concat = torch.cat(x_list, dim=-1) # Base Raw Features
        
        # --- Feature Injection with Masking ---
        if self.physics_encoder is not None:
            # Pass ocean_mask to skip land computation
            phys_emb = self.physics_encoder(noisy_targets_active, ocean_mask=ocean_mask_active) 
            x_concat = torch.cat([x_concat, phys_emb], dim=-1)
            
        grid_nodes = self.input_projector(x_concat)
        
        if self.noise_mlp is not None:
            w_noise = self.noise_mlp(noise_levels.view(-1, 1)).unsqueeze(1)
            grid_nodes = grid_nodes + w_noise

        mesh_nodes = self.mesh_node_embedder.weight.unsqueeze(0).expand(B, -1, -1)
        gm_feats = self.grid_mesh_edge_features.unsqueeze(0).expand(B, -1, -1)
        m_feats = self.mesh_edge_features.unsqueeze(0).expand(B, -1, -1)
        mg_feats = self.mesh_grid_edge_features.unsqueeze(0).expand(B, -1, -1)
        
        gm_edge_weights, mg_edge_weights, mesh_mask, ocean_mask_bool = None, None, None, None
        
        if ocean_mask_active is not None:
            ocean_mask_bool = (ocean_mask_active > 0.5)
            senders_idx = self.grid_mesh_edges[0]
            gm_edge_weights = ocean_mask_bool[:, senders_idx].float()
            mesh_mask = self._compute_mesh_mask(ocean_mask_bool)
            mg_receivers_idx = self.mesh_grid_edges[1]
            mg_edge_weights = ocean_mask_bool[:, mg_receivers_idx].float()

        # GNN Pass
        mesh_nodes, _ = self.grid_mesh_gnn((grid_nodes, mesh_nodes), gm_feats, self.grid_mesh_edges[0], self.grid_mesh_edges[1], edge_weights=gm_edge_weights)
        mesh_nodes = self.mesh_gnn(mesh_nodes, self.mesh_edges, m_feats, node_mask=mesh_mask)
        grid_update, _ = self.mesh_grid_gnn((mesh_nodes, grid_nodes), mg_feats, self.mesh_grid_edges[0], self.mesh_grid_edges[1], edge_weights=mg_edge_weights)
        
        output = self.output_projector(grid_update)
        if ocean_mask_bool is not None:
            output = output * ocean_mask_bool.unsqueeze(-1).to(output.dtype)
        if use_compact_grid:
            dense_output = torch.zeros(B, N_grid, output.shape[-1], device=output.device, dtype=output.dtype)
            dense_output[:, active_idx] = output
            output = dense_output
        return output
