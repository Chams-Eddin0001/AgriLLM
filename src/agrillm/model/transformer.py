"""
AgriLLM Transformer Model — Transformer Block

A single Transformer decoder block combining:
1. Layer-normalized causal self-attention with residual connection
2. Layer-normalized feed-forward network with residual connection

We use Pre-LayerNorm (applying LayerNorm before the sublayer rather than
after), which is the standard in modern LLMs (GPT-2 and later). This
improves training stability compared to Post-LayerNorm.

    Block(x) = x + Attention(LayerNorm(x))
             = prev + FFN(LayerNorm(prev))
"""

from __future__ import annotations

import torch
import torch.nn as nn

from agrillm.model.attention import CausalSelfAttention
from agrillm.model.feed_forward import FeedForward


class TransformerBlock(nn.Module):
    """A single Transformer decoder block.

    Args:
        embed_dim: Embedding dimension.
        num_heads: Number of attention heads.
        ff_dim: Feed-forward hidden dimension.
        dropout: Dropout probability.
        context_length: Maximum sequence length.
        activation: Activation function for FFN.
        layer_norm_eps: Epsilon for layer normalization.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        dropout: float = 0.1,
        context_length: int = 256,
        activation: str = "gelu",
        layer_norm_eps: float = 1e-5,
    ):
        super().__init__()

        # Pre-LayerNorm for attention
        self.ln1 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.attention = CausalSelfAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            dropout=dropout,
            context_length=context_length,
        )

        # Pre-LayerNorm for feed-forward
        self.ln2 = nn.LayerNorm(embed_dim, eps=layer_norm_eps)
        self.feed_forward = FeedForward(
            embed_dim=embed_dim,
            ff_dim=ff_dim,
            dropout=dropout,
            activation=activation,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim).
            attention_mask: Optional mask of shape (batch_size, seq_len).

        Returns:
            Output tensor of shape (batch_size, seq_len, embed_dim).
        """
        # Self-attention with residual connection (Pre-LN)
        x = x + self.attention(self.ln1(x), attention_mask=attention_mask)

        # Feed-forward with residual connection (Pre-LN)
        x = x + self.feed_forward(self.ln2(x))

        return x
