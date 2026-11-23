"""
AgriLLM Text Generator

Loads a trained checkpoint + tokenizer and generates text with:
temperature, top-k, top-p (nucleus), repetition penalty, EOS stopping.

Prompt layout mirrors training (see AgriDataset):
    <bos> <lang> prompt-tokens ...  -> model continues until <eos> or max_new_tokens

NOTE: this is a base language model (next-token prediction), not an
instruction-tuned assistant. It continues text; it does not reliably answer
questions until it has been trained on Q&A data (see docs/ROADMAP.md).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch

from agrillm.config import ModelConfig
from agrillm.model.language_model import AgriLLMModel
from agrillm.tokenizer.bpe_tokenizer import AgriTokenizer

VALID_LANGS = ("ar", "tn", "fr", "en")


class AgriGenerator:
    def __init__(self, model: AgriLLMModel, tokenizer: AgriTokenizer, device: str = "cpu"):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.tokenizer = tokenizer
        self.context_length = model.config.context_length

        # Tokens the model must never emit while generating (everything special except <eos>).
        blocked = []
        for tok in ("<pad>", "<unk>", "<bos>", "<ar>", "<tn>", "<fr>", "<en>", "<crop>"):
            tid = tokenizer.token_to_id(tok)
            if tid is not None and tid < model.config.vocab_size:
                blocked.append(tid)
        self._blocked_ids = blocked

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str | Path,
        tokenizer_dir: str | Path = "data/tokenizer",
        device: str = "cpu",
    ) -> "AgriGenerator":
        ckpt = torch.load(checkpoint_path, map_location=device)
        model_cfg = ModelConfig(**ckpt["model_config"])
        model = AgriLLMModel(model_cfg)
        model.load_state_dict(ckpt["model"])
        tokenizer = AgriTokenizer.load(tokenizer_dir)
        if tokenizer.get_vocab_size() > model_cfg.vocab_size:
            raise ValueError(
                f"Tokenizer vocab ({tokenizer.get_vocab_size()}) is larger than the model's "
                f"vocab ({model_cfg.vocab_size}). Wrong tokenizer for this checkpoint."
            )
        return cls(model, tokenizer, device=device)

    def _build_prompt_ids(self, prompt: str, lang: Optional[str]) -> list[int]:
        ids = [self.tokenizer.bos_token_id]
        if lang:
            lang_id = self.tokenizer.token_to_id(f"<{lang}>")
            if lang_id is not None:
                ids.append(lang_id)
        ids.extend(self.tokenizer.encode(prompt, add_special_tokens=False))
        return ids

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        lang: Optional[str] = None,
        max_new_tokens: int = 100,
        temperature: float = 0.8,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = 0.95,
        repetition_penalty: float = 1.1,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        """Generate a continuation of `prompt`.

        Returns dict with: text (continuation only), prompt_tokens, new_tokens, stopped_by_eos.
        """
        if lang is not None and lang not in VALID_LANGS:
            raise ValueError(f"lang must be one of {VALID_LANGS} or None, got {lang!r}")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")

        gen = torch.Generator(device="cpu")
        if seed is not None:
            gen.manual_seed(seed)

        prompt_ids = self._build_prompt_ids(prompt, lang)
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        eos_id = self.tokenizer.eos_token_id
        new_ids: list[int] = []
        stopped = False

        for _ in range(max_new_tokens):
            window = ids[:, -self.context_length:]
            logits = self.model(window)["logits"][:, -1, :].float()  # (1, V)

            if self._blocked_ids:
                logits[:, self._blocked_ids] = float("-inf")

            if repetition_penalty and repetition_penalty != 1.0 and new_ids:
                seen = torch.tensor(sorted(set(new_ids)), device=logits.device)
                vals = logits[0, seen]
                logits[0, seen] = torch.where(
                    vals > 0, vals / repetition_penalty, vals * repetition_penalty
                )

            if temperature is None or temperature <= 0:
                next_id = int(torch.argmax(logits, dim=-1).item())
            else:
                logits = logits / temperature

                if top_k is not None and top_k > 0:
                    k = min(top_k, logits.size(-1))
                    kth = torch.topk(logits, k).values[:, -1, None]
                    logits = logits.masked_fill(logits < kth, float("-inf"))

                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
                    probs = torch.softmax(sorted_logits, dim=-1)
                    cum = torch.cumsum(probs, dim=-1)
                    remove = cum - probs > top_p  # keep the first token that crosses top_p
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    logits = torch.full_like(logits, float("-inf")).scatter(
                        1, sorted_idx, sorted_logits
                    )

                probs = torch.softmax(logits, dim=-1).cpu()
                next_id = int(torch.multinomial(probs, 1, generator=gen).item())

            if next_id == eos_id:
                stopped = True
                break

            new_ids.append(next_id)
            ids = torch.cat(
                [ids, torch.tensor([[next_id]], dtype=torch.long, device=self.device)], dim=1
            )

        return {
            "text": self.tokenizer.decode(new_ids, skip_special_tokens=True),
            "prompt_tokens": len(prompt_ids),
            "new_tokens": len(new_ids),
            "stopped_by_eos": stopped,
        }


# Backward-compatibility alias so both TextGenerator and AgriGenerator work
TextGenerator = AgriGenerator
