

# Copyright 2024 OceanCast Project.
# Multi-Layer Perceptron (MLP)
# Standard building block for GNNs and Transformers.

import torch
import torch.nn as nn
from typing import Optional


# Purpose: Encapsulate the logic for mlp.
# Context: This class belongs to the OceanCast model stack or its supporting graph logic.
# Note: Keep its stored state and public methods aligned with the surrounding flow.
# Contract: The interface is defined by the class body below.

class MLP(nn.Module):

    # Purpose: Initialize instance state and wire the dependencies required by this object.
    # Context: This method belongs to MLP and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        num_layers: int,
        activation: str = "swish",
        use_layer_norm: bool = True,
        dropout: float = 0.0
    ):
        """
        Args:
            input_size: Dimension of input features
            hidden_size: Dimension of hidden layers
            output_size: Dimension of output features
            num_layers: Total number of linear layers (minimum 1)
            activation: Activation function name ('swish', 'relu', 'gelu', 'tanh')
            use_layer_norm: Whether to apply LayerNorm after each hidden layer
            dropout: Dropout probability
        """
        super().__init__()
        
        layers = []
        in_dim = input_size
        
        # If num_layers < 1, it's invalid, but let's assume at least 1 (linear projection)
        if num_layers < 1:
            raise ValueError("MLP num_layers must be >= 1")

        # Hidden layers
        for _ in range(num_layers - 1):
            layers.append(nn.Linear(in_dim, hidden_size))
            if use_layer_norm:
                layers.append(nn.LayerNorm(hidden_size))
            
            layers.append(self._get_activation(activation))
            
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            
            in_dim = hidden_size
            
        # Output layer (No activation, no norm usually)
        layers.append(nn.Linear(in_dim, output_size))
        
        self.net = nn.Sequential(*layers)


    # Purpose: Handle the logic for get activation.
    # Context: This method belongs to MLP and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def _get_activation(self, name):
        if name == "swish": return nn.SiLU()
        if name == "relu": return nn.ReLU()
        if name == "gelu": return nn.GELU()
        if name == "tanh": return nn.Tanh()
        return nn.SiLU()


    # Purpose: Run the logic associated with this symbol.
    # Context: This method belongs to MLP and sits on the OceanCast model stack or its supporting graph logic.
    # Note: Keep state updates and shape assumptions aligned with the rest of the class.
    # Contract: Inputs and outputs are defined by the signature and surrounding object state.

    def forward(self, x):
        return self.net(x)
