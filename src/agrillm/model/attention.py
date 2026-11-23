"""
AgriLLM Transformer Model — Causal Multi-Head Self-Attention

Implements scaled dot-product attention with a causal (autoregressive) mask.
The model can only attend to previous positions, preventing information
leakage from future tokens.

Mathematical details:
    Attention(Q, K, V) = softmax(Q @ K^T / sqrt(d_k) + mask) @ V

    where:
    - Q, K, V are query, key, value projections of shape (B, H, T, D)
    - d_k = embed_dim / num_heads (head dimension)
    - mask is a causal mask: -inf for future positions, 0 for valid positions
    - B = batch size, H = num_heads, T = sequence length, D = head_dim
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention.

    Projects input into Q, K, V using a single linear layer for efficiency,
    splits into heads, applies scaled dot-product attention with causal masking,
    then projects back.

    Args:
        embed_dim: Total embedding dimension.
        num_heads: Number of attention heads.
        dropout: Dropout probability for attention weights.
        context_length: Maximum sequence length (for causal mask buffer).
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        context_length: int = 256,
    ):
        super().__init__()
        assert embed_dim % num_heads == 0, (
            f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})"
        )

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = math.sqrt(self.head_dim)

        # Combined QKV projection for efficiency (one matmul instead of three)
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        # Output projection
        self.out_proj = nn.Linear(embed_dim, embed_dim)

        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Register causal mask as a buffer (not a parameter, but saved in state_dict)
        # Upper triangular matrix of -inf: positions where attention is forbidden
        causal_mask = torch.triu(
            torch.ones(context_length, context_length, dtype=torch.bool),
            diagonal=1,
        )
        self.register_buffer("causal_mask", causal_mask)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: Input tensor of shape (batch_size, seq_len, embed_dim).
            attention_mask: Optional boolean or binary mask of shape (batch_size, seq_len)
                            where 1 (or True) indicates a valid token and 0 (or False) indicates padding.

        Returns:
            Output tensor of shape (batch_size, seq_len, embed_dim).
        """
        B, T, C = x.shape
        assert C == self.embed_dim, f"Expected embed_dim={self.embed_dim}, got {C}"
        assert T <= self.causal_mask.shape[0], (
            f"Sequence length {T} exceeds context_length {self.causal_mask.shape[0]}"
        )

        # Project to Q, K, V and reshape for multi-head attention
        # qkv shape: (B, T, 3 * embed_dim)
        qkv = self.qkv_proj(x)

        # Split into Q, K, V each of shape (B, T, embed_dim)
        # Then reshape to (B, T, num_heads, head_dim) and transpose to (B, num_heads, T, head_dim)
        qkv = qkv.reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, H, T, D)
        q, k, v = qkv.unbind(0)  # each (B, H, T, D)

        # Compute attention scores: (B, H, T, D) @ (B, H, D, T) -> (B, H, T, T)
        attn_weights = (q @ k.transpose(-2, -1)) / self.scale

        # Apply causal mask: set future positions to -inf before softmax
        attn_weights = attn_weights.masked_fill(
            self.causal_mask[:T, :T].unsqueeze(0).unsqueeze(0),  # (1, 1, T, T)
            float("-inf"),
        )

        # Apply key padding mask if provided: prevent attending to padding positions
        if attention_mask is not None:
            # attention_mask shape: (B, T) -> (B, 1, 1, T)
            key_mask = (attention_mask == 0).unsqueeze(1).unsqueeze(2)
            attn_weights = attn_weights.masked_fill(key_mask, float("-inf"))

        # Softmax and nan_to_num (prevents NaN when an entire row is masked, e.g. for padding queries)
        attn_weights = F.softmax(attn_weights, dim=-1)
        attn_weights = torch.nan_to_num(attn_weights, nan=0.0)
        attn_weights = self.attn_dropout(attn_weights)

        # Apply attention to values: (B, H, T, T) @ (B, H, T, D) -> (B, H, T, D)
        attn_output = attn_weights @ v

        # Reshape back: (B, H, T, D) -> (B, T, H, D) -> (B, T, embed_dim)
        attn_output = attn_output.transpose(1, 2).contiguous().reshape(B, T, C)

        # Final projection and dropout
        output = self.out_proj(attn_output)
        output = self.resid_dropout(output)

        return output
