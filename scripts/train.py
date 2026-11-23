"""
Train AgriLLM.

Usage (from the project root):
    python scripts/train.py --config configs/experimental.json --run-name smoke
    python scripts/train.py --config configs/research.json --run-name v1 --epochs 20
    python scripts/train.py --config configs/research.json --run-name v1 --resume checkpoints/v1/last.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch

from agrillm.config import AgriLLMConfig
from agrillm.data.dataset import create_dataloaders
from agrillm.model.language_model import AgriLLMModel
from agrillm.tokenizer.bpe_tokenizer import AgriTokenizer
from agrillm.training.trainer import Trainer

MIN_TOKENS_WARNING = 1_000_000


def main() -> None:
    ap = argparse.ArgumentParser(description="Train AgriLLM")
    ap.add_argument("--config", default="configs/experimental.json")
    ap.add_argument("--run-name", default="run")
    ap.add_argument("--device", default=None, help="cpu | cuda | mps (overrides config)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None, help="Early stopping patience (eval rounds)")
    ap.add_argument("--resume", default=None, help="Path to a checkpoint to resume from")
    args = ap.parse_args()

    cfg = AgriLLMConfig.load(args.config)
    if args.device:
        cfg.training.device = args.device
    if args.epochs:
        cfg.training.max_epochs = args.epochs
    if args.max_steps:
        cfg.training.max_steps = args.max_steps
    if args.batch_size:
        cfg.data.batch_size = args.batch_size
    if args.patience is not None:
        cfg.training.early_stopping_patience = args.patience
    if cfg.training.device == "cuda" and not torch.cuda.is_available():
        print("CUDA requested but not available, falling back to CPU.")
        cfg.training.device = "cpu"

    tokenizer = AgriTokenizer.load(cfg.data.tokenizer_dir)

    # The tokenizer is the source of truth for vocab size. The config value is only a target;
    # with a small corpus BPE learns fewer merges than requested.
    actual_vocab = tokenizer.get_vocab_size()
    if actual_vocab != cfg.model.vocab_size:
        print(f"Model vocab_size {cfg.model.vocab_size} -> {actual_vocab} (matching trained tokenizer)")
        cfg.model.vocab_size = actual_vocab
        cfg.tokenizer.vocab_size = actual_vocab

    loaders = create_dataloaders(
        processed_dir=cfg.data.processed_dir,
        tokenizer=tokenizer,
        batch_size=cfg.data.batch_size,
        max_seq_length=cfg.model.context_length,
        num_workers=cfg.data.num_workers,
        seed=cfg.data.seed,
        shuffle_train=cfg.data.shuffle_train,
    )

    train_tokens = sum(
        min(len(s["token_ids"]) - 1, cfg.model.context_length)
        for s in loaders["train"].dataset.samples
    )
    print(f"Train samples: {len(loaders['train'].dataset)} | ~{train_tokens:,} tokens")
    if train_tokens < MIN_TOKENS_WARNING:
        print(
            f"\n!! WARNING: only ~{train_tokens:,} training tokens (< {MIN_TOKENS_WARNING:,}).\n"
            "!! The model will overfit/memorize and produce poor text. This is fine for a\n"
            "!! pipeline smoke test, not for AgriConnect. Collect real data first\n"
            "!! (scripts/ingest_real_data.py).\n"
        )

    model = AgriLLMModel(cfg.model)
    print(model.summary())

    trainer = Trainer(model, loaders["train"], loaders["val"], cfg, run_name=args.run_name)
    if args.resume:
        trainer.load_checkpoint(args.resume)
        print(f"Resumed from {args.resume} at step {trainer.step}")

    trainer.train()

    test_result = None
    try:
        from agrillm.evaluation.metrics import evaluate_model

        test_result = evaluate_model(model, loaders["test"], trainer.device)
    except Exception as e:  # keep training result even if test eval fails
        print(f"Test evaluation failed: {e}")
    if test_result:
        print(f"TEST  loss {test_result['loss']}  ppl {test_result['perplexity']}")
        print(f"      per language: {test_result['per_language']}")


if __name__ == "__main__":
    main()
