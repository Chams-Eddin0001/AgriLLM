"""
AgriLLM Trainer

Training loop for the decoder-only Transformer:
- AdamW with weight decay applied only to matrices (not biases / LayerNorm / embeddings)
- Linear warmup + cosine / linear / constant LR schedule
- Gradient accumulation and gradient clipping
- Periodic validation (loss + perplexity, per language)
- Checkpointing: step_N.pt (last N kept), last.pt, best.pt (lowest val loss)
- JSONL training log in logs/<run_name>.jsonl
- Resume from a checkpoint (model, optimizer, scheduler, step; epoch boundary is approximate)
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

import torch
from torch.utils.data import DataLoader

from agrillm.config import AgriLLMConfig
from agrillm.evaluation.metrics import evaluate_model
from agrillm.model.language_model import AgriLLMModel


def build_optimizer(model: AgriLLMModel, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """AdamW with no weight decay on 1-D params (biases, LayerNorm) and embeddings."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "embedding" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def make_lr_lambda(warmup_steps: int, total_steps: int, kind: str = "cosine", min_ratio: float = 0.1):
    """Return a multiplier function for LambdaLR."""

    def fn(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        if kind == "constant":
            return 1.0
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(max(progress, 0.0), 1.0)
        if kind == "linear":
            return max(min_ratio, 1.0 - progress)
        # cosine
        return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return fn


class Trainer:
    """Trains an AgriLLMModel.

    Args:
        model: The model to train.
        train_loader / val_loader: DataLoaders yielding the dicts from agri_collate_fn.
        config: Full AgriLLMConfig (uses config.training and config.model).
        run_name: Name used for the checkpoint subfolder and the log file.
    """

    def __init__(
        self,
        model: AgriLLMModel,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        config: AgriLLMConfig,
        run_name: str = "run",
    ):
        self.cfg = config
        self.tcfg = config.training
        self.run_name = run_name

        self.device = torch.device(self.tcfg.device)
        self.model = model.to(self.device)
        self.train_loader = train_loader
        self.val_loader = val_loader

        torch.manual_seed(self.tcfg.seed)

        self.accum = self.tcfg.gradient_accumulation_steps
        steps_per_epoch = max(1, math.ceil(len(train_loader) / self.accum))
        if self.tcfg.max_steps is not None:
            self.total_steps = self.tcfg.max_steps
        else:
            self.total_steps = steps_per_epoch * self.tcfg.max_epochs
        self.steps_per_epoch = steps_per_epoch

        self.optimizer = build_optimizer(self.model, self.tcfg.learning_rate, self.tcfg.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer,
            make_lr_lambda(self.tcfg.warmup_steps, self.total_steps, self.tcfg.scheduler_type),
        )

        self.use_amp = bool(self.tcfg.use_amp and self.device.type == "cuda")

        self.step = 0
        self.best_val_loss = float("inf")
        self.patience_counter = 0
        self.early_stopped = False

        self.ckpt_dir = Path(self.tcfg.checkpoint_dir) / run_name
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_dir = Path(self.tcfg.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = log_dir / f"{run_name}.jsonl"

    # ------------------------------------------------------------------ logging
    def _log(self, record: dict[str, Any]) -> None:
        record = {"time": round(time.time(), 2), "step": self.step, **record}
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    # -------------------------------------------------------------- checkpoints
    def save_checkpoint(self, name: str) -> Path:
        path = self.ckpt_dir / name
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "step": self.step,
                "best_val_loss": self.best_val_loss,
                "model_config": asdict(self.cfg.model),
                "run_name": self.run_name,
            },
            path,
        )
        return path

    def _prune_checkpoints(self) -> None:
        keep = self.tcfg.keep_last_n_checkpoints
        step_files = sorted(
            self.ckpt_dir.glob("step_*.pt"),
            key=lambda p: int(p.stem.split("_")[1]),
        )
        for old in step_files[:-keep] if keep > 0 else step_files:
            old.unlink(missing_ok=True)

    def load_checkpoint(self, path: str | Path) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.scheduler.load_state_dict(ckpt["scheduler"])
        self.step = int(ckpt["step"])
        self.best_val_loss = float(ckpt.get("best_val_loss", float("inf")))

    # --------------------------------------------------------------------- eval
    def evaluate(self) -> Optional[dict[str, Any]]:
        if self.val_loader is None or len(self.val_loader) == 0:
            return None
        return evaluate_model(self.model, self.val_loader, self.device)

    def _eval_and_checkpoint_best(self) -> bool:
        result = self.evaluate()
        if result is None:
            return False
        self._log({"event": "eval", **result})
        print(
            f"  [eval] step {self.step}  val_loss {result['loss']:.4f}  "
            f"ppl {result['perplexity']:.2f}"
        )
        if result["loss"] < self.best_val_loss:
            self.best_val_loss = result["loss"]
            self.patience_counter = 0
            self.save_checkpoint("best.pt")
        else:
            self.patience_counter += 1
            patience = getattr(self.tcfg, "early_stopping_patience", None)
            if patience is not None and patience > 0 and self.patience_counter >= patience:
                msg = (
                    f"Early stopping triggered at step {self.step}: "
                    f"val_loss has not improved for {self.patience_counter} evals."
                )
                print(f"  [early stopping] {msg}")
                self._log({
                    "event": "early_stop",
                    "step": self.step,
                    "patience": patience,
                    "patience_counter": self.patience_counter,
                    "best_val_loss": self.best_val_loss,
                    "current_val_loss": result["loss"],
                })
                self.early_stopped = True
                return True
        return False

    # -------------------------------------------------------------------- train
    def train(self) -> dict[str, Any]:
        self.model.train()
        start = time.time()
        tokens_seen = 0
        running_loss, running_n = 0.0, 0
        last_train_loss = float("nan")

        print(
            f"Training '{self.run_name}' on {self.device} | "
            f"{self.model.count_parameters():,} params | "
            f"{self.total_steps} optimizer steps ({self.steps_per_epoch}/epoch)"
        )

        self.optimizer.zero_grad(set_to_none=True)
        done = self.step >= self.total_steps
        epoch = 0

        while not done:
            micro = 0
            n_batches = len(self.train_loader)
            for i, batch in enumerate(self.train_loader):
                input_ids = batch["input_ids"].to(self.device)
                targets = batch["targets"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)

                with torch.autocast(
                    device_type=self.device.type,
                    dtype=torch.bfloat16,
                    enabled=self.use_amp,
                ):
                    out = self.model(input_ids, targets=targets, attention_mask=attention_mask)
                    loss = out["loss"]

                (loss / self.accum).backward()
                micro += 1
                tokens_seen += int(attention_mask.sum().item())
                running_loss += float(loss.item())
                running_n += 1

                is_last_batch = (i == n_batches - 1)
                if micro % self.accum == 0 or is_last_batch:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.tcfg.grad_clip_norm)
                    self.optimizer.step()
                    self.scheduler.step()
                    self.optimizer.zero_grad(set_to_none=True)
                    self.step += 1
                    micro = 0

                    if self.step % self.tcfg.log_every_n_steps == 0 and running_n > 0:
                        last_train_loss = running_loss / running_n
                        lr = self.scheduler.get_last_lr()[0]
                        self._log({
                            "event": "train",
                            "epoch": epoch,
                            "loss": round(last_train_loss, 4),
                            "lr": lr,
                            "tokens_seen": tokens_seen,
                        })
                        print(
                            f"  step {self.step}/{self.total_steps}  "
                            f"loss {last_train_loss:.4f}  lr {lr:.2e}"
                        )
                        running_loss, running_n = 0.0, 0

                    if self.step % self.tcfg.eval_every_n_steps == 0:
                        should_stop = self._eval_and_checkpoint_best()
                        self.model.train()
                        if should_stop:
                            done = True
                            break

                    if self.step % self.tcfg.save_every_n_steps == 0:
                        self.save_checkpoint(f"step_{self.step}.pt")
                        self._prune_checkpoints()

                    if self.step >= self.total_steps:
                        done = True
                        break
            epoch += 1

        # Final eval + checkpoints
        if not self.early_stopped:
            self._eval_and_checkpoint_best()
        self.save_checkpoint("last.pt")

        elapsed = time.time() - start
        summary = {
            "steps": self.step,
            "epochs_run": epoch,
            "tokens_seen": tokens_seen,
            "best_val_loss": None if self.best_val_loss == float("inf") else self.best_val_loss,
            "last_train_loss": None if math.isnan(last_train_loss) else round(last_train_loss, 4),
            "early_stopped": self.early_stopped,
            "elapsed_sec": round(elapsed, 1),
            "checkpoint_dir": str(self.ckpt_dir),
        }
        self._log({"event": "done", **summary})
        print(f"Done: {summary}")
        return summary
