

# Copyright 2024 OceanCast Project.
# Sparse Transformer (Processor)
# [Fix P0]: Changed mask fill value from -1e9 to -1e4 for fp16 stability.
# [ONNX Patch]: Replace index_reduce_ / index_add_ with scatter_reduce / scatter_add
#               to improve torch.export -> ONNX compatibility.

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

from .mlp_pytorch import MLP
from .deep_typed_graph_net_pytorch import ConditionalLayerNorm



# Purpose: Encapsulate the logic for masked sparse multi head attention.
# Context: This class belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep its stored state and public methods aligned with the surrounding flow.
# Contract: The interface is defined by the class body below.

class MaskedSparseMultiHeadAttention(nn.Module):

    # Purpose: Initialize instance state and wire the dependencies required by this object.
    # Context: This method belongs to MaskedSparseMultiHeadAttention and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def __init__(self, embed_dim: int, num_heads: int, edge_dim: int, dropout: float = 0.0):
        super().__init__()
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim ** -0.5

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.edge_bias_proj = nn.Linear(edge_dim, num_heads)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)


    # Purpose: Run the logic associated with this symbol.
    # Context: This method belongs to MaskedSparseMultiHeadAttention and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        node_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:

        B, N, C = query.shape
        E = edge_index.shape[1]

        # Projections
        q = self.q_proj(query).view(B, N, self.num_heads, self.head_dim)
        k = self.k_proj(key).view(B, N, self.num_heads, self.head_dim)
        v = self.v_proj(value).view(B, N, self.num_heads, self.head_dim)

        senders, receivers = edge_index[0], edge_index[1]

        q_gather = q[:, receivers]
        k_gather = k[:, senders]
        v_gather = v[:, senders]

        attn_scores = torch.sum(q_gather * k_gather, dim=-1) * self.scaling
        edge_bias = self.edge_bias_proj(edge_attr)
        attn_scores = attn_scores + edge_bias

        # Masking
        edge_mask = None
        if node_mask is not None:
            sender_mask = node_mask[:, senders]
            receiver_mask = node_mask[:, receivers]
            edge_mask = sender_mask & receiver_mask
            mask_expanded = edge_mask.unsqueeze(-1)

            # [Fix P0] Use -1e4 instead of -1e9 for fp16 stability.
            attn_scores = attn_scores.masked_fill(~mask_expanded, -1e4)

        # Max-Subtraction (ONNX-friendlier scatter_reduce version)
        attn_scores_f32 = attn_scores.float()

        batch_offsets = (torch.arange(B, device=q.device) * N).view(B, 1)
        flat_receivers = (receivers.view(1, E) + batch_offsets).view(-1)  # [B*E]

        flat_max_scores = torch.full(
            (B * N, self.num_heads),
            -1e4,
            device=q.device,
            dtype=torch.float32
        )
        flat_attn_scores = attn_scores_f32.view(B * E, self.num_heads)

        receiver_index_2d = flat_receivers.unsqueeze(-1).expand(-1, self.num_heads)
        flat_max_scores = flat_max_scores.scatter_reduce(
            0,
            receiver_index_2d,
            flat_attn_scores,
            reduce="amax",
            include_self=False
        )

        max_val_gathered = flat_max_scores[flat_receivers].view(B, E, self.num_heads).to(attn_scores.dtype)

        attn_scores = attn_scores - max_val_gathered
        attn_scores = torch.clamp(attn_scores, min=-50.0, max=50.0)

        original_dtype = attn_scores.dtype
        attn_scores = attn_scores.float()
        attn_weights = torch.exp(attn_scores)

        # Hard Zero-out of masked edges
        if edge_mask is not None:
            attn_weights = attn_weights * edge_mask.unsqueeze(-1).float()

        # Sum per receiver (scatter_add version)
        flat_attn_sum = torch.zeros(
            B * N,
            self.num_heads,
            device=q.device,
            dtype=torch.float32
        )
        flat_attn_weights = attn_weights.view(B * E, self.num_heads)
        flat_attn_sum = flat_attn_sum.scatter_add(
            0,
            receiver_index_2d,
            flat_attn_weights
        )

        attn_sum_gathered = flat_attn_sum[flat_receivers].view(B, E, self.num_heads)

        attn_norm = attn_weights / (attn_sum_gathered + 1e-6)
        attn_norm = attn_norm.to(original_dtype)
        attn_norm = self.dropout(attn_norm)

        # Aggregate (scatter_add version)
        attn_out_edge = attn_norm.unsqueeze(-1) * v_gather
        flat_out_edge = attn_out_edge.view(B * E, self.num_heads, self.head_dim)
        if flat_out_edge.dtype != q.dtype:
            flat_out_edge = flat_out_edge.to(q.dtype)

        flat_out = torch.zeros(
            B * N,
            self.num_heads,
            self.head_dim,
            device=q.device,
            dtype=q.dtype
        )
        receiver_index_3d = flat_receivers.view(-1, 1, 1).expand(-1, self.num_heads, self.head_dim)
        flat_out = flat_out.scatter_add(
            0,
            receiver_index_3d,
            flat_out_edge
        )

        out = flat_out.view(B, N, C)
        return self.out_proj(out)



# Purpose: Encapsulate the logic for sparse transformer block.
# Context: This class belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep its stored state and public methods aligned with the surrounding flow.
# Contract: The interface is defined by the class body below.

class SparseTransformerBlock(nn.Module):

    # Purpose: Initialize instance state and wire the dependencies required by this object.
    # Context: This method belongs to SparseTransformerBlock and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def __init__(self, embed_dim: int, num_heads: int, edge_dim: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MaskedSparseMultiHeadAttention(embed_dim, num_heads, edge_dim, dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(
            input_size=embed_dim,
            hidden_size=embed_dim * 4,
            output_size=embed_dim,
            num_layers=2,
            activation="gelu",
            use_layer_norm=False
        )
        self.dropout = nn.Dropout(dropout)


    # Purpose: Run the logic associated with this symbol.
    # Context: This method belongs to SparseTransformerBlock and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        node_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if node_mask is not None:
            x = x * node_mask.unsqueeze(-1).to(x.dtype)

        resid = x
        x = self.norm1(x)
        x = self.attn(x, x, x, edge_index, edge_attr, node_mask=node_mask)
        x = resid + self.dropout(x)

        resid = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = resid + self.dropout(x)

        if node_mask is not None:
            x = x * node_mask.unsqueeze(-1).to(x.dtype)

        return x



# Purpose: Encapsulate the logic for sparse transformer.
# Context: This class belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep its stored state and public methods aligned with the surrounding flow.
# Contract: The interface is defined by the class body below.

class SparseTransformer(nn.Module):

    # Purpose: Initialize instance state and wire the dependencies required by this object.
    # Context: This method belongs to SparseTransformer and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def __init__(
        self,
        input_node_size: int,
        input_edge_size: int,
        hidden_size: int,
        num_layers: int = 4,
        num_heads: int = 8,
        dropout: float = 0.0
    ):
        super().__init__()
        self.in_proj = nn.Linear(input_node_size, hidden_size) if input_node_size != hidden_size else nn.Identity()
        self.blocks = nn.ModuleList([
            SparseTransformerBlock(hidden_size, num_heads, input_edge_size, dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(hidden_size)


    # Purpose: Run the logic associated with this symbol.
    # Context: This method belongs to SparseTransformer and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
        node_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        x = self.in_proj(x)
        for block in self.blocks:
            x = block(x, edge_index, edge_attr, node_mask=node_mask)
        x = self.final_norm(x)
        return x
