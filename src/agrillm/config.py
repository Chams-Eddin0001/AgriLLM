"""
AgriLLM Configuration System

Defines all model, training, data, and tokenizer configurations as
dataclasses. Configurations are serializable to/from JSON for
reproducibility.

Design decisions:
- Dataclasses for type safety and IDE support.
- Separate config classes for each subsystem (model, training, data, tokenizer).
- A master AgriLLMConfig that composes all sub-configs.
- Factory methods for predefined configurations (experimental, research).
- JSON serialization for experiment tracking and reproducibility.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


@dataclass
class ModelConfig:
    """Decoder-only Transformer architecture configuration.

    All dimensions must satisfy:
    - embed_dim must be divisible by num_heads
    - ff_dim is typically 4x embed_dim
    """
    vocab_size: int = 8000
    context_length: int = 256
    embed_dim: int = 256
    num_heads: int = 8
    num_layers: int = 6
    ff_dim: int = 1024
    dropout: float = 0.1
    tie_embeddings: bool = True
    activation: str = "gelu"
    layer_norm_eps: float = 1e-5

    def __post_init__(self):
        if self.embed_dim % self.num_heads != 0:
            raise ValueError(
                f"embed_dim ({self.embed_dim}) must be divisible by "
                f"num_heads ({self.num_heads})"
            )
        if self.vocab_size < 1:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.context_length < 1:
            raise ValueError(f"context_length must be positive, got {self.context_length}")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")

    @property
    def head_dim(self) -> int:
        return self.embed_dim // self.num_heads

    @property
    def num_parameters_estimate(self) -> int:
        """Rough estimate of total trainable parameters.

        Components:
        - Token embeddings: vocab_size * embed_dim
        - Positional embeddings: context_length * embed_dim
        - Per layer:
            - Attention QKV projections: 3 * embed_dim * embed_dim
            - Attention output projection: embed_dim * embed_dim
            - FF layer: 2 * embed_dim * ff_dim (up + down)
            - Layer norms: 4 * embed_dim (2 norms * (weight + bias))
        - Final layer norm: 2 * embed_dim
        - LM head: vocab_size * embed_dim (0 if tied)
        """
        token_emb = self.vocab_size * self.embed_dim
        pos_emb = self.context_length * self.embed_dim

        per_layer = (
            3 * self.embed_dim * self.embed_dim  # QKV
            + 3 * self.embed_dim  # QKV biases
            + self.embed_dim * self.embed_dim  # output projection
            + self.embed_dim  # output projection bias
            + 2 * self.embed_dim * self.ff_dim  # FF up + down
            + self.ff_dim + self.embed_dim  # FF biases
            + 4 * self.embed_dim  # 2 layer norms (weight + bias each)
        )

        final_ln = 2 * self.embed_dim
        lm_head = 0 if self.tie_embeddings else self.vocab_size * self.embed_dim

        return token_emb + pos_emb + self.num_layers * per_layer + final_ln + lm_head


@dataclass
class TokenizerConfig:
    """BPE tokenizer configuration."""
    vocab_size: int = 8000
    min_frequency: int = 2
    special_tokens: list[str] = field(default_factory=lambda: [
        "<pad>", "<unk>", "<bos>", "<eos>",
    ])
    model_type: str = "bpe"  # "bpe" or "unigram"
    normalization: str = "nfkc"  # Unicode normalization form
    # Path to save/load the trained tokenizer
    save_path: Optional[str] = None


@dataclass
class DataConfig:
    """Data pipeline configuration."""
    raw_dir: str = "data/raw"
    processed_dir: str = "data/processed"
    tokenizer_dir: str = "data/tokenizer"
    evaluation_dir: str = "data/evaluation"
    # Train/validation/test split ratios
    train_ratio: float = 0.90
    val_ratio: float = 0.05
    test_ratio: float = 0.05
    # Data loading
    max_seq_length: int = 256  # Should match model context_length
    batch_size: int = 32
    num_workers: int = 0  # 0 = main process (safest for low RAM)
    shuffle_train: bool = True
    seed: int = 42

    def __post_init__(self):
        total = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"Split ratios must sum to 1.0, got {total:.4f}"
            )


@dataclass
class TrainingConfig:
    """Training hyperparameters."""
    # Optimization
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    max_epochs: int = 10
    max_steps: Optional[int] = None  # If set, overrides max_epochs
    warmup_steps: int = 100
    grad_clip_norm: float = 1.0
    # Accumulate gradients to simulate larger batches on limited memory
    gradient_accumulation_steps: int = 1
    # Scheduler
    scheduler_type: str = "cosine"  # "cosine", "linear", or "constant"
    # Checkpointing
    checkpoint_dir: str = "checkpoints"
    save_every_n_steps: int = 500
    keep_last_n_checkpoints: int = 3
    # Logging
    log_dir: str = "logs"
    log_every_n_steps: int = 10
    eval_every_n_steps: int = 100
    # Early stopping
    early_stopping_patience: Optional[int] = None
    # Reproducibility
    seed: int = 42
    # Device
    device: str = "cpu"  # "cpu", "cuda", "mps"
    # Mixed precision (float16) — only useful with GPU
    use_amp: bool = False

    def __post_init__(self):
        if self.learning_rate <= 0:
            raise ValueError(f"learning_rate must be positive, got {self.learning_rate}")
        if self.gradient_accumulation_steps < 1:
            raise ValueError(
                f"gradient_accumulation_steps must be >= 1, "
                f"got {self.gradient_accumulation_steps}"
            )


@dataclass
class AgriLLMConfig:
    """Master configuration composing all sub-configurations."""
    project_name: str = "AgriLLM"
    version: str = "0.1.0"
    description: str = "Multilingual agricultural language model"
    model: ModelConfig = field(default_factory=ModelConfig)
    tokenizer: TokenizerConfig = field(default_factory=TokenizerConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def __post_init__(self):
        # Ensure consistency between model and data configs
        if self.data.max_seq_length != self.model.context_length:
            self.data.max_seq_length = self.model.context_length
        # Ensure tokenizer vocab matches model vocab
        if self.tokenizer.vocab_size != self.model.vocab_size:
            self.tokenizer.vocab_size = self.model.vocab_size

    def save(self, path: str | Path) -> None:
        """Save configuration to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str | Path) -> "AgriLLMConfig":
        """Load configuration from JSON file."""
        path = Path(path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return cls(
            project_name=data.get("project_name", "AgriLLM"),
            version=data.get("version", "0.1.0"),
            description=data.get("description", ""),
            model=ModelConfig(**data.get("model", {})),
            tokenizer=TokenizerConfig(**data.get("tokenizer", {})),
            data=DataConfig(**data.get("data", {})),
            training=TrainingConfig(**data.get("training", {})),
        )

    @classmethod
    def experimental(cls) -> "AgriLLMConfig":
        """Minimal configuration for smoke testing.

        ~200K parameters. Runs quickly on CPU.
        Use this to verify that the full pipeline works end-to-end
        before scaling up.
        """
        return cls(
            project_name="AgriLLM-experimental",
            description="Minimal smoke-test configuration",
            model=ModelConfig(
                vocab_size=1000,
                context_length=64,
                embed_dim=128,
                num_heads=4,
                num_layers=2,
                ff_dim=512,
                dropout=0.1,
                tie_embeddings=True,
            ),
            tokenizer=TokenizerConfig(
                vocab_size=1000,
                min_frequency=1,
            ),
            data=DataConfig(
                max_seq_length=64,
                batch_size=16,
            ),
            training=TrainingConfig(
                learning_rate=1e-3,
                max_epochs=5,
                warmup_steps=10,
                save_every_n_steps=50,
                log_every_n_steps=5,
                eval_every_n_steps=25,
            ),
        )

    @classmethod
    def research(cls) -> "AgriLLMConfig":
        """Research configuration for actual training.

        ~5M parameters. Needs a GPU or patience on CPU.
        """
        return cls(
            project_name="AgriLLM-research",
            description="Research-grade configuration",
            model=ModelConfig(
                vocab_size=8000,
                context_length=256,
                embed_dim=256,
                num_heads=8,
                num_layers=6,
                ff_dim=1024,
                dropout=0.1,
                tie_embeddings=True,
            ),
            tokenizer=TokenizerConfig(
                vocab_size=8000,
                min_frequency=2,
            ),
            data=DataConfig(
                max_seq_length=256,
                batch_size=32,
            ),
            training=TrainingConfig(
                learning_rate=3e-4,
                max_epochs=10,
                warmup_steps=100,
                gradient_accumulation_steps=2,
            ),
        )

    def summary(self) -> str:
        """Human-readable configuration summary."""
        params = self.model.num_parameters_estimate
        if params >= 1_000_000:
            param_str = f"{params / 1_000_000:.1f}M"
        elif params >= 1_000:
            param_str = f"{params / 1_000:.1f}K"
        else:
            param_str = str(params)

        lines = [
            f"{'=' * 50}",
            f"  {self.project_name} v{self.version}",
            f"  {self.description}",
            f"{'=' * 50}",
            f"",
            f"  Model Architecture:",
            f"    Vocabulary:      {self.model.vocab_size:,}",
            f"    Context length:  {self.model.context_length}",
            f"    Embedding dim:   {self.model.embed_dim}",
            f"    Attention heads: {self.model.num_heads}",
            f"    Layers:          {self.model.num_layers}",
            f"    FF dimension:    {self.model.ff_dim}",
            f"    Dropout:         {self.model.dropout}",
            f"    Tied embeddings: {self.model.tie_embeddings}",
            f"    Est. parameters: {param_str} ({params:,})",
            f"",
            f"  Tokenizer:",
            f"    Type:            {self.tokenizer.model_type}",
            f"    Vocab size:      {self.tokenizer.vocab_size:,}",
            f"    Special tokens:  {self.tokenizer.special_tokens}",
            f"",
            f"  Training:",
            f"    Learning rate:   {self.training.learning_rate}",
            f"    Batch size:      {self.data.batch_size}",
            f"    Grad accum:      {self.training.gradient_accumulation_steps}",
            f"    Effective batch: {self.data.batch_size * self.training.gradient_accumulation_steps}",
            f"    Max epochs:      {self.training.max_epochs}",
            f"    Device:          {self.training.device}",
            f"{'=' * 50}",
        ]
        return "\n".join(lines)
