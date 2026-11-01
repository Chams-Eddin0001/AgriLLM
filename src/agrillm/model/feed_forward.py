"""
AgriLLM Transformer Model — Feed-Forward Network

Implements the position-wise feed-forward network used in each
Transformer block. This is a two-layer MLP with GELU activation:

    FFN(x) = Linear_2(GELU(Linear_1(x)))

The first linear layer expands the dimension (embed_dim -> ff_dim),
and the second contracts it back (ff_dim -> embed_dim).

GELU (Gaussian Error Linear Unit) is preferred over ReLU for language
models as it provides a smooth approximation that often leads to
better training dynamics.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FeedForward(nn.Module):
    """Position-wise feed-forward network.

    Args:
        embed_dim: Input/output dimension.
        ff_dim: Hidden dimension (typically 4x embed_dim).
        dropout: Dropout probability.
        activation: Activation function name ("gelu" or "relu").
    """

    def __init__(
        self,
        embed_dim: int,
        ff_dim: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()

        self.fc1 = nn.Linear(embed_dim, ff_dim)
        self.fc2 = nn.Linear(ff_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)

        if activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "relu":
            self.activation = nn.ReLU()
        else:
            raise ValueError(f"Unknown activation: {activation}. Use 'gelu' or 'relu'.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim).

        Returns:
            Output tensor of shape (batch_size, seq_len, embed_dim).
        """
        x = self.fc1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x
