

# Copyright 2024 OceanCast Project.
# Deep Typed Graph Network (GNN Block)
# [Modified] Degree Normalization DISABLED for Ablation Test.
# Only Weighted Sum is performed.

import torch
import torch.nn as nn
from typing import Tuple, Optional, Union, List

from .mlp_pytorch import MLP


# Purpose: Encapsulate the logic for conditional layer norm.
# Context: This class belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep its stored state and public methods aligned with the surrounding flow.
# Contract: The interface is defined by the class body below.

class ConditionalLayerNorm(nn.Module):
    """
    Conditional Layer Normalization.
    Gamma and Beta are derived from a condition vector (e.g. noise level or edge embedding).
    Used by SparseTransformer.
    """

    # Purpose: Initialize instance state and wire the dependencies required by this object.
    # Context: This method belongs to ConditionalLayerNorm and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def __init__(self, normalized_shape: int, cond_dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(normalized_shape, elementwise_affine=False)
        self.linear = nn.Linear(cond_dim, normalized_shape * 2)
        
        # Init: scale to 1, shift to 0
        self.linear.weight.data.zero_()
        self.linear.bias.data.zero_()
        self.linear.bias.data[:normalized_shape] = 1.0


    # Purpose: Run the logic associated with this symbol.
    # Context: This method belongs to ConditionalLayerNorm and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: [B, N, C] or [B, C]
        # cond: [B, cond_dim] or [B, N, cond_dim] matching x structure logic
        
        # Calculate gamma, beta from condition
        out = self.linear(cond)
        gamma, beta = torch.chunk(out, 2, dim=-1)
        
        return self.norm(x) * gamma + beta


# Purpose: Encapsulate the logic for interaction network.
# Context: This class belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep its stored state and public methods aligned with the surrounding flow.
# Contract: The interface is defined by the class body below.

class InteractionNetwork(nn.Module):
    """
    Interaction Network (Battaglia et al., 2016) / GraphNet block.
    Supports:
    1. Bipartite Graphs (Grid->Mesh, Mesh->Grid) via tuple inputs.
    2. Edge Gating (Mask-aware).
    [ABLATION] Degree Normalization is turned OFF.
    """

    # Purpose: Initialize instance state and wire the dependencies required by this object.
    # Context: This method belongs to InteractionNetwork and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def __init__(
        self,
        input_node_size: int,
        input_edge_size: int,
        hidden_size: int,
        output_size: int,
        hidden_layers: int = 2,
        activation: str = "swish",
        use_layer_norm: bool = True,
    ):
        super().__init__()
        
        # Edge Model: f_e(v_s, v_r, e) -> e'
        edge_input_size = input_node_size * 2 + input_edge_size
        self.edge_mlp = MLP(
            input_size=edge_input_size,
            hidden_size=hidden_size,
            output_size=output_size,
            num_layers=hidden_layers,
            activation=activation,
            use_layer_norm=use_layer_norm
        )
        
        # Node Model: f_v(v_r, agg_e') -> v_r'
        # Updates the Receiver nodes.
        node_input_size = input_node_size + output_size
        self.node_mlp = MLP(
            input_size=node_input_size,
            hidden_size=hidden_size,
            output_size=output_size,
            num_layers=hidden_layers,
            activation=activation,
            use_layer_norm=use_layer_norm
        )
        
        # Residual connection handling
        self.edge_res_proj = nn.Linear(input_edge_size, output_size) if input_edge_size != output_size else nn.Identity()
        self.node_res_proj = nn.Linear(input_node_size, output_size) if input_node_size != output_size else nn.Identity()


    # Purpose: Run the logic associated with this symbol.
    # Context: This method belongs to InteractionNetwork and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def forward(
        self, 
        node_features: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], 
        edge_features: torch.Tensor, 
        senders: torch.Tensor, 
        receivers: torch.Tensor,
        edge_weights: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            node_features: Tensor [B, N, C] OR Tuple (SenderNodes [B, Ns, C], ReceiverNodes [B, Nr, C])
            edge_features: [B, E, Ce]
            senders: [E] indices into SenderNodes
            receivers: [E] indices into ReceiverNodes
            edge_weights: [B, E] or [E] for gating
        """
        # Handle Bipartite vs Homogeneous Input
        if isinstance(node_features, tuple):
            sender_nodes, receiver_nodes = node_features
        else:
            sender_nodes = receiver_nodes = node_features

        B, _, _ = sender_nodes.shape
        Nr = receiver_nodes.shape[1] # Number of receiver nodes
        
        # Gather Features
        # senders index into sender_nodes, receivers index into receiver_nodes
        sender_features = sender_nodes[:, senders, :]     # [B, E, C]
        receiver_features = receiver_nodes[:, receivers, :] # [B, E, C]
        
        # Edge Update
        # [B, E, 2*C_node + C_edge]
        edge_input = torch.cat([sender_features, receiver_features, edge_features], dim=-1)
        updated_edges = self.edge_mlp(edge_input)
        
        # Residual for Edges
        if isinstance(self.edge_res_proj, nn.Identity):
            updated_edges = updated_edges + edge_features
        else:
            updated_edges = updated_edges + self.edge_res_proj(edge_features)
            
        # Message Aggregation (Mask-aware)
        messages = updated_edges
        
        if edge_weights is not None:
            # Gating: w * e'
            if edge_weights.ndim == 1:
                w = edge_weights.view(1, -1, 1)
            elif edge_weights.ndim == 2:
                w = edge_weights.unsqueeze(-1)
            else:
                w = edge_weights
            messages = messages * w
            
        # Init Buffer for RECEIVER nodes
        # Use messages.dtype to prevent Float/Half mismatch in AMP
        aggr_messages = torch.zeros(B, Nr, messages.shape[-1], device=sender_nodes.device, dtype=messages.dtype)
        
        # Sum Aggregation
        aggr_messages.index_add_(1, receivers, messages)
        
        # [ABLATION] Degree Normalization Disabled
        # We suspect small degree values are causing instability (1/eps).
        # We revert to pure Weighted Sum Aggregation.
        #
        # if edge_weights is not None:
        #     # ... (original normalization logic commented out) ...
        #     pass

        # Node Update (Receiver Nodes Only)
        node_input = torch.cat([receiver_nodes, aggr_messages], dim=-1)
        updated_receivers = self.node_mlp(node_input)
        
        # Residual for Nodes
        if isinstance(self.node_res_proj, nn.Identity):
            updated_receivers = updated_receivers + receiver_nodes
        else:
            updated_receivers = updated_receivers + self.node_res_proj(receiver_nodes)
            
        return updated_receivers, updated_edges


# Purpose: Encapsulate the logic for deep typed graph net.
# Context: This class belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep its stored state and public methods aligned with the surrounding flow.
# Contract: The interface is defined by the class body below.

class DeepTypedGraphNet(nn.Module):
    """
    Multi-layer GNN wrapper.
    """

    # Purpose: Initialize instance state and wire the dependencies required by this object.
    # Context: This method belongs to DeepTypedGraphNet and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def __init__(
        self,
        input_node_size: int,
        input_edge_size: int,
        hidden_size: int,
        output_size: int,
        num_blocks: int = 1,
        hidden_layers: int = 2,
    ):
        super().__init__()
        self.blocks = nn.ModuleList()
        
        # First block
        self.blocks.append(InteractionNetwork(
            input_node_size=input_node_size,
            input_edge_size=input_edge_size,
            hidden_size=hidden_size,
            output_size=hidden_size if num_blocks > 1 else output_size,
            hidden_layers=hidden_layers
        ))
        
        # Subsequent blocks
        for i in range(1, num_blocks):
            is_last = (i == num_blocks - 1)
            self.blocks.append(InteractionNetwork(
                input_node_size=hidden_size,
                input_edge_size=hidden_size,
                hidden_size=hidden_size,
                output_size=output_size if is_last else hidden_size,
                hidden_layers=hidden_layers
            ))


    # Purpose: Run the logic associated with this symbol.
    # Context: This method belongs to DeepTypedGraphNet and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def forward(
        self, 
        node_features: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]], 
        edge_features: torch.Tensor, 
        senders: torch.Tensor, 
        receivers: torch.Tensor,
        edge_weights: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        
        current_nodes = node_features
        current_edges = edge_features
        
        for block in self.blocks:
            updated_recv, updated_edges = block(
                current_nodes, 
                current_edges, 
                senders, 
                receivers,
                edge_weights=edge_weights
            )
            
            if isinstance(current_nodes, tuple):
                current_nodes = (current_nodes[0], updated_recv)
            else:
                current_nodes = updated_recv
            
            current_edges = updated_edges
            
        if isinstance(current_nodes, tuple):
            return current_nodes[1], current_edges
        else:
            return current_nodes, current_edges
