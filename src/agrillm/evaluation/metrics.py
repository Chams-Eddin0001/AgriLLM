"""
AgriLLM Evaluation Metrics

Loss / perplexity evaluation, overall and per language (ar, tn, fr, en).
Token-weighted: every non-padded target token counts equally, so long
documents are not under-weighted relative to short ones.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from agrillm.model.language_model import AgriLLMModel


def _perplexity(mean_loss: float) -> float:
    # Clamp the exponent so a diverged model reports a large number instead of overflowing.
    return math.exp(min(mean_loss, 20.0))


@torch.no_grad()
def evaluate_model(
    model: AgriLLMModel,
    loader: DataLoader,
    device: torch.device | str = "cpu",
    ignore_index: int = -1,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Compute token-weighted loss and perplexity over a DataLoader.

    Returns:
        {
          "loss": float, "perplexity": float, "tokens": int,
          "per_language": {lang: {"loss", "perplexity", "tokens"}}
        }
    """
    was_training = model.training
    model.eval()

    total_loss = 0.0
    total_tokens = 0
    lang_loss: dict[str, float] = {}
    lang_tokens: dict[str, int] = {}

    for b_idx, batch in enumerate(loader):
        if max_batches is not None and b_idx >= max_batches:
            break

        input_ids = batch["input_ids"].to(device)
        targets = batch["targets"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        languages = batch["languages"]

        logits = model(input_ids, attention_mask=attention_mask)["logits"]
        B, T, V = logits.shape

        per_token = F.cross_entropy(
            logits.reshape(-1, V),
            targets.reshape(-1),
            ignore_index=ignore_index,
            reduction="none",
        ).view(B, T)
        valid = (targets != ignore_index)

        sample_loss = (per_token * valid).sum(dim=1)  # (B,)
        sample_tokens = valid.sum(dim=1)              # (B,)

        total_loss += float(sample_loss.sum().item())
        total_tokens += int(sample_tokens.sum().item())

        for i, lang in enumerate(languages):
            lang_loss[lang] = lang_loss.get(lang, 0.0) + float(sample_loss[i].item())
            lang_tokens[lang] = lang_tokens.get(lang, 0) + int(sample_tokens[i].item())

    if was_training:
        model.train()

    mean_loss = total_loss / max(total_tokens, 1)
    per_language = {}
    for lang, tok in lang_tokens.items():
        l = lang_loss[lang] / max(tok, 1)
        per_language[lang] = {
            "loss": round(l, 4),
            "perplexity": round(_perplexity(l), 3),
            "tokens": tok,
        }

    return {
        "loss": round(mean_loss, 4),
        "perplexity": round(_perplexity(mean_loss), 3),
        "tokens": total_tokens,
        "per_language": per_language,
    }
