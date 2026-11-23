"""
LLM backend for AgriLLM: a pretrained multilingual instruct model (QLoRA-fine-tuned
adapter) + retrieval over the agricultural knowledge base (RAG).

Same `generate()` contract as AgriGenerator, plus a `sources` list, so the FastAPI
server and AgriConnect keep working unchanged.

Env (read by server.py):
    AGRILLM_BACKEND=llm
    AGRILLM_ADAPTER=checkpoints/llm/agri-gemma-v1       # LoRA adapter dir (optional)
    AGRILLM_BASE_MODEL=google/gemma-3-4b-it              # optional, else read from adapter dir
    AGRILLM_RAG_DIR=data/rag                             # optional, built by scripts/build_rag_index.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

VALID_LANGS = ("ar", "tn", "fr", "en")
DEFAULT_BASE = "unsloth/gemma-3-4b-it-unsloth-bnb-4bit"
EMBED_MODEL = "intfloat/multilingual-e5-small"

SYSTEM = {
    "en": (
        "You are AgriLLM, an agricultural assistant for farmers in Tunisia. Answer in English, "
        "clearly and concisely. Use the reference notes when they are relevant; if they do not "
        "contain the answer and you are not sure, say so instead of guessing. For pesticide, "
        "fertilizer or dosage questions, recommend confirming with a qualified agricultural engineer."
    ),
    "fr": (
        "Vous êtes AgriLLM, un assistant agricole pour les agriculteurs en Tunisie. Répondez en "
        "français, de façon claire et concise. Utilisez les notes de référence si elles sont "
        "pertinentes ; si elles ne contiennent pas la réponse et que vous n'êtes pas sûr, dites-le "
        "au lieu d'inventer. Pour pesticides, engrais ou doses, recommandez un ingénieur agronome."
    ),
    "ar": (
        "أنت AgriLLM، مساعد زراعي للفلاحين في تونس. أجب بالعربية بشكل واضح وموجز. استعمل المراجع "
        "المرفقة إذا كانت مناسبة، وإذا لم تجد الجواب فيها ولم تكن متأكدًا فقل ذلك ولا تخمّن. "
        "في أسئلة المبيدات والأسمدة والجرعات انصح بالرجوع إلى مهندس فلاحي مختص."
    ),
}


def detect_lang(text: str) -> str:
    arabic = sum(1 for c in text if "\u0600" <= c <= "\u06ff")
    if arabic > max(3, len(text) * 0.2):
        return "ar"
    fr_hits = sum(1 for w in (" le ", " la ", " les ", " des ", " en ", " pour ", " comment ", "é", "è", "à") if w in f" {text.lower()} ")
    return "fr" if fr_hits >= 2 else "en"


class Retriever:
    def __init__(self, rag_dir: str | Path, device: str = "cpu"):
        from sentence_transformers import SentenceTransformer

        rag_dir = Path(rag_dir)
        self.emb = np.load(rag_dir / "embeddings.npy")
        import json

        with open(rag_dir / "meta.jsonl", encoding="utf-8") as f:
            self.meta = [json.loads(l) for l in f if l.strip()]
        self.model = SentenceTransformer(EMBED_MODEL, device=device)

    def search(self, query: str, k: int = 4, min_score: float = 0.78) -> list[dict]:
        q = self.model.encode(["query: " + query], normalize_embeddings=True)[0]
        scores = self.emb @ q
        top = np.argsort(-scores)[:k]
        return [
            {**self.meta[i], "score": float(scores[i])}
            for i in top
            if scores[i] >= min_score
        ]


class GGUFGenerator:
    def __init__(self, gguf_path: str | Path, retriever: Optional[Retriever] = None, n_gpu_layers: int = 15):
        from llama_cpp import Llama

        self.llm = Llama(
            model_path=str(gguf_path),
            n_ctx=2048,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )
        self.retriever = retriever

    def _messages(self, prompt: str, lang: str, hits: list[dict]) -> list[dict]:
        sys_prompt = SYSTEM.get(lang, SYSTEM["en"])
        if hits:
            ctx = "\n\n".join(f"[{i + 1}] {h['text'][:1200]}" for i, h in enumerate(hits))
            header = {"ar": "مراجع:", "fr": "Notes de référence :"}.get(lang, "Reference notes:")
            sys_prompt = f"{sys_prompt}\n\n{header}\n{ctx}"
        return [{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt}]

    def generate(
        self,
        prompt: str,
        lang: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.3,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = 0.9,
        repetition_penalty: float = 1.05,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        if lang is not None and lang not in VALID_LANGS:
            raise ValueError(f"lang must be one of {VALID_LANGS} or None, got {lang!r}")
        lang_eff = "ar" if lang == "tn" else (lang or detect_lang(prompt))

        hits = self.retriever.search(prompt) if self.retriever else []
        msgs = self._messages(prompt, lang_eff, hits)

        response = self.llm.create_chat_completion(
            messages=msgs,
            max_tokens=max_new_tokens,
            temperature=temperature if temperature > 0 else 0.0,
            top_p=top_p or 0.9,
            repeat_penalty=repetition_penalty,
            seed=seed,
        )
        choice = response["choices"][0]["message"]
        usage = response.get("usage", {})
        return {
            "text": choice.get("content", "").strip(),
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "new_tokens": usage.get("completion_tokens", 0),
            "stopped_by_eos": response["choices"][0].get("finish_reason") == "stop",
            "sources": [
                {"doc_id": h["doc_id"], "title": h["title"], "source": h["source"], "score": round(h["score"], 3)}
                for h in hits
            ],
        }


class LLMGenerator:
    def __init__(self, model, tokenizer, retriever: Optional[Retriever] = None):
        self.model = model.eval()
        self.tok = tokenizer
        self.retriever = retriever

    @classmethod
    def load(
        cls,
        adapter_dir: Optional[str] = None,
        base_model: Optional[str] = None,
        rag_dir: Optional[str] = None,
    ) -> Any:
        import os
        import glob

        # 1. Check for GGUF model first (optimal for CPU & 2GB VRAM)
        gguf_path = os.environ.get("AGRILLM_GGUF_PATH")
        if not gguf_path:
            candidates = (
                glob.glob("checkpoints/*.gguf")
                + glob.glob("checkpoints/*/*.gguf")
                + glob.glob("checkpoints/*/*/*.gguf")
            )
            if candidates:
                gguf_path = candidates[0]

        if gguf_path and Path(gguf_path).exists():
            print(f"Loading high-performance GGUF model from {gguf_path}...")
            retriever = None
            if rag_dir and (Path(rag_dir) / "embeddings.npy").exists():
                retriever = Retriever(rag_dir, device="cpu")
            return GGUFGenerator(gguf_path, retriever=retriever)

        # 2. Fall back to PyTorch/PEFT
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if base_model is None and adapter_dir:
            cfg_file = Path(adapter_dir) / "adapter_config.json"
            if cfg_file.exists():
                import json
                try:
                    with open(cfg_file) as f:
                        base_model = json.load(f).get("base_model_name_or_path")
                except Exception:
                    pass
            if not base_model and (Path(adapter_dir) / "base_model.txt").exists():
                base_model = (Path(adapter_dir) / "base_model.txt").read_text(encoding="utf-8").strip()
        base_model = base_model or DEFAULT_BASE

        tok_source = adapter_dir if adapter_dir and (Path(adapter_dir) / "tokenizer_config.json").exists() else base_model
        tok = AutoTokenizer.from_pretrained(tok_source)
        if torch.cuda.is_available():
            bnb = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                base_model, quantization_config=bnb, device_map={"": 0}
            )
        else:  # CPU: use a small model (e.g. gemma-3-1b-it) or the merged/GGUF route
            model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch.bfloat16)

        if adapter_dir and Path(adapter_dir).exists():
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, adapter_dir)

        retriever = None
        if rag_dir and (Path(rag_dir) / "embeddings.npy").exists():
            retriever = Retriever(rag_dir, device="cpu")
        return cls(model, tok, retriever)

    def _messages(self, prompt: str, lang: str, hits: list[dict]) -> list[dict]:
        sys_prompt = SYSTEM.get(lang, SYSTEM["en"])
        if hits:
            ctx = "\n\n".join(f"[{i + 1}] {h['text'][:1200]}" for i, h in enumerate(hits))
            header = {"ar": "مراجع:", "fr": "Notes de référence :"}.get(lang, "Reference notes:")
            sys_prompt = f"{sys_prompt}\n\n{header}\n{ctx}"
        return [{"role": "system", "content": sys_prompt}, {"role": "user", "content": prompt}]

    @torch.no_grad()
    def generate(
        self,
        prompt: str,
        lang: Optional[str] = None,
        max_new_tokens: int = 256,
        temperature: float = 0.3,
        top_k: Optional[int] = 40,
        top_p: Optional[float] = 0.9,
        repetition_penalty: float = 1.05,
        seed: Optional[int] = None,
    ) -> dict[str, Any]:
        if lang is not None and lang not in VALID_LANGS:
            raise ValueError(f"lang must be one of {VALID_LANGS} or None, got {lang!r}")
        lang_eff = "ar" if lang == "tn" else (lang or detect_lang(prompt))

        hits = self.retriever.search(prompt) if self.retriever else []
        msgs = self._messages(prompt, lang_eff, hits)
        try:
            ids = self.tok.apply_chat_template(
                msgs, add_generation_prompt=True, return_tensors="pt"
            )
        except TypeError:
            ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt")
        if not torch.is_tensor(ids):
            ids = ids["input_ids"]
        ids = ids.to(self.model.device)

        if seed is not None:
            torch.manual_seed(seed)
        do_sample = temperature is not None and temperature > 0
        gen_kwargs: dict[str, Any] = dict(
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
            pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id,
            do_sample=do_sample,
        )
        if do_sample:
            gen_kwargs.update(temperature=temperature, top_p=top_p or 1.0, top_k=top_k or 0)

        out = self.model.generate(ids, **gen_kwargs)
        new = out[0, ids.shape[1]:]
        stopped = bool((new == self.tok.eos_token_id).any().item()) if len(new) else False
        return {
            "text": self.tok.decode(new, skip_special_tokens=True).strip(),
            "prompt_tokens": int(ids.shape[1]),
            "new_tokens": int(len(new)),
            "stopped_by_eos": stopped,
            "sources": [
                {"doc_id": h["doc_id"], "title": h["title"], "source": h["source"], "score": round(h["score"], 3)}
                for h in hits
            ],
        }
