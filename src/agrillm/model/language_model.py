"""
AgriLLM — Complete Decoder-Only Transformer Language Model

This module assembles all components into the final model:
1. Token embeddings
2. Learned positional embeddings
3. Stack of Transformer blocks
4. Final layer normalization
5. Language modeling head (optional weight tying)

The model predicts the next token in an autoregressive manner:
    P(token_t | token_1, ..., token_{t-1})

Architecture follows GPT-2 style with Pre-LayerNorm Transformer blocks.

Weight tying: When enabled, the token embedding matrix is shared with
the output projection (language modeling head). This reduces parameter
count and often improves performance for small models.
Reference: Press & Wolf, 2017 — "Using the Output Embedding to Improve Language Models"
"""

from __future__ import annotations

import torch
import torch.nn as nn

from agrillm.config import ModelConfig
from agrillm.model.transformer import TransformerBlock


class AgriLLMModel(nn.Module):
    """Decoder-only Transformer language model.

    Args:
        config: ModelConfig with all architecture hyperparameters.
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        # Token embeddings: map token IDs to dense vectors
        self.token_embedding = nn.Embedding(config.vocab_size, config.embed_dim)

        # Learned positional embeddings: encode position information
        # Shape: (1, context_length, embed_dim) — the 1 is for broadcasting over batch
        self.position_embedding = nn.Embedding(config.context_length, config.embed_dim)

        # Embedding dropout
        self.embedding_dropout = nn.Dropout(config.dropout)

        # Stack of Transformer blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(
                embed_dim=config.embed_dim,
                num_heads=config.num_heads,
                ff_dim=config.ff_dim,
                dropout=config.dropout,
                context_length=config.context_length,
                activation=config.activation,
                layer_norm_eps=config.layer_norm_eps,
            )
            for _ in range(config.num_layers)
        ])

        # Final layer normalization (Pre-LN architecture requires this)
        self.final_ln = nn.LayerNorm(config.embed_dim, eps=config.layer_norm_eps)

        # Language modeling head: project from embed_dim to vocab_size
        self.lm_head = nn.Linear(config.embed_dim, config.vocab_size, bias=False)

        # Weight tying: share embedding weights with output projection
        if config.tie_embeddings:
            self.lm_head.weight = self.token_embedding.weight

        # Initialize weights
        self._init_weights()

        # Register position indices as a buffer
        pos_ids = torch.arange(config.context_length, dtype=torch.long)
        self.register_buffer("position_ids", pos_ids)

    def _init_weights(self):
        """Initialize model weights.

        Uses the scheme from GPT-2:
        - Normal distribution with std=0.02 for embeddings and linear layers
        - Zero initialization for biases
        - Scaled initialization for residual projections (1/sqrt(2*num_layers))

        The residual scaling prevents the residual stream from growing
        too large in deep networks.
        """
        init_std = 0.02
        residual_scale = 1.0 / (2.0 * self.config.num_layers) ** 0.5

        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=init_std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=init_std)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

        # Scale residual projections (attention output and FFN output)
        for block in self.blocks:
            nn.init.normal_(
                block.attention.out_proj.weight,
                mean=0.0,
                std=init_std * residual_scale,
            )
            nn.init.normal_(
                block.feed_forward.fc2.weight,
                mean=0.0,
                std=init_std * residual_scale,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Args:
            input_ids: Token IDs of shape (batch_size, seq_len).
            targets: Target token IDs of shape (batch_size, seq_len).
                     If provided, computes cross-entropy loss.
            attention_mask: Optional mask of shape (batch_size, seq_len)
                            where 1 indicates valid token and 0 indicates padding.

        Returns:
            Dictionary with:
            - "logits": Raw predictions of shape (batch_size, seq_len, vocab_size)
            - "loss": Cross-entropy loss (only if targets provided)
        """
        B, T = input_ids.shape
        assert T <= self.config.context_length, (
            f"Sequence length {T} exceeds context_length {self.config.context_length}"
        )

        # Get token embeddings
        token_emb = self.token_embedding(input_ids)  # (B, T, embed_dim)

        # Get positional embeddings
        positions = self.position_ids[:T]  # (T,)
        pos_emb = self.position_embedding(positions)  # (T, embed_dim)

        # Combine embeddings (pos_emb broadcasts over batch dimension)
        x = self.embedding_dropout(token_emb + pos_emb)

        # Pass through Transformer blocks
        for block in self.blocks:
            x = block(x, attention_mask=attention_mask)

        # Final layer normalization
        x = self.final_ln(x)

        # Project to vocabulary
        logits = self.lm_head(x)  # (B, T, vocab_size)

        result = {"logits": logits}

        # Compute loss if targets are provided
        if targets is not None:
            # Reshape for cross-entropy: (B*T, vocab_size) vs (B*T,)
            loss = nn.functional.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=-1,  # Allow padding with -1
            )
            result["loss"] = loss

        return result

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 50,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Generate tokens autoregressively.

        Args:
            input_ids: Starting token IDs of shape (batch_size, seq_len).
            max_new_tokens: Number of tokens to generate.
            temperature: Sampling temperature (1.0 = normal, <1 = more focused, >1 = more random).
            top_k: If set, only sample from the top-k most likely tokens.

        Returns:
            Generated token IDs of shape (batch_size, seq_len + max_new_tokens).
        """
        self.eval()

        for _ in range(max_new_tokens):
            # Crop input to context length if needed
            idx_cond = input_ids[:, -self.config.context_length:]

            # Forward pass
            output = self(idx_cond)
            logits = output["logits"]

            # Get logits for the last position only
            logits = logits[:, -1, :] / temperature  # (B, vocab_size)

            # Optional top-k filtering
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")

            # Convert to probabilities
            probs = torch.softmax(logits, dim=-1)

            # Sample next token
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # Append to sequence
            input_ids = torch.cat([input_ids, next_token], dim=1)

        return input_ids

    def count_parameters(self) -> int:
        """Count total trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def count_all_parameters(self) -> int:
        """Count all parameters (including non-trainable)."""
        return sum(p.numel() for p in self.parameters())

    def summary(self) -> str:
        """Human-readable model summary."""
        total_params = self.count_parameters()
        if total_params >= 1_000_000:
            param_str = f"{total_params / 1_000_000:.2f}M"
        elif total_params >= 1_000:
            param_str = f"{total_params / 1_000:.1f}K"
        else:
            param_str = str(total_params)

        lines = [
            "AgriLLM Model Summary",
            "=" * 40,
            f"Vocabulary size:   {self.config.vocab_size:,}",
            f"Context length:    {self.config.context_length}",
            f"Embedding dim:     {self.config.embed_dim}",
            f"Attention heads:   {self.config.num_heads}",
            f"Head dimension:    {self.config.head_dim}",
            f"Layers:            {self.config.num_layers}",
            f"FF dimension:      {self.config.ff_dim}",
            f"Dropout:           {self.config.dropout}",
            f"Tied embeddings:   {self.config.tie_embeddings}",
            f"Total parameters:  {param_str} ({total_params:,})",
            "=" * 40,
        ]
        return "\n".join(lines)
