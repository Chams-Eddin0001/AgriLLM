"""
Download large agricultural datasets from HuggingFace and merge with local AgriLLM data.

Datasets:
  1. AI4Agr/CROP-dataset       — 210K+ agricultural Q&A pairs
  2. KisanVaani/agriculture-qa-english-only — 22K+ Q&A
  3. Govind222/Farming-SFT      — farming instruction data

Reads  : data/sft/train.jsonl  (local multilingual Q&A, if exists)
Writes : data/combined_sft/train.jsonl, data/combined_sft/val.jsonl

Run:
    pip install datasets
    python scripts/download_large_datasets.py
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

SYSTEM_PROMPTS = {
    "en": (
        "You are AgriLLM, an agricultural assistant for farmers in Tunisia. Answer in English, "
        "clearly and concisely. If you are not sure, say so. For pesticide, fertilizer or dosage "
        "questions, recommend confirming with a qualified agricultural engineer."
    ),
    "fr": (
        "Vous êtes AgriLLM, un assistant agricole pour les agriculteurs en Tunisie. Répondez en "
        "français, de façon claire et concise. En cas de doute, dites-le. Pour les pesticides, "
        "engrais ou doses, recommandez de consulter un ingénieur agronome."
    ),
    "ar": (
        "أنت AgriLLM، مساعد زراعي للفلاحين في تونس. أجب بالعربية بشكل واضح وموجز. إذا لم تكن متأكدًا "
        "فاذكر ذلك. في أسئلة المبيدات والأسمدة والجرعات، انصح بالرجوع إلى مهندس فلاحي مختص."
    ),
}

HF_DATASETS = [
    {
        "name": "AI4Agr/CROP-dataset",
        "label": "CROP-dataset",
        "q_fields": ["question", "instruction", "input"],
        "a_fields": ["answer", "output", "response"],
    },
    {
        "name": "KisanVaani/agriculture-qa-english-only",
        "label": "KisanVaani",
        "q_fields": ["question", "instruction", "input"],
        "a_fields": ["answer", "output", "response"],
    },
    {
        "name": "Govind222/Farming-SFT",
        "label": "Farming-SFT",
        "q_fields": ["question", "instruction", "input"],
        "a_fields": ["answer", "output", "response"],
    },
]

OUT = Path("data/combined_sft")


def _get_field(row: dict, fields: list[str]) -> str:
    for f in fields:
        v = row.get(f, "")
        if v and isinstance(v, str) and len(v.strip()) > 10:
            return v.strip()
    return ""


def main() -> None:
    from datasets import load_dataset

    random.seed(42)
    all_rows: list[dict] = []

    # --- HuggingFace datasets ---
    for ds_cfg in HF_DATASETS:
        prev = len(all_rows)
        print(f"📥 Downloading {ds_cfg['name']}...")
        try:
            ds = load_dataset(ds_cfg["name"], split="train")
            for row in ds:
                q = _get_field(row, ds_cfg["q_fields"])
                a = _get_field(row, ds_cfg["a_fields"])
                if q and a:
                    all_rows.append({
                        "source": ds_cfg["label"],
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPTS["en"]},
                            {"role": "user", "content": q},
                            {"role": "assistant", "content": a},
                        ],
                    })
            print(f"  ✅ {ds_cfg['label']}: {len(all_rows) - prev:,} rows")
        except Exception as e:
            print(f"  ⚠️  {ds_cfg['label']} failed: {e}")

    # --- Local AgriLLM data ---
    local_path = Path("data/sft/train.jsonl")
    if local_path.exists():
        prev = len(all_rows)
        print("📥 Loading local AgriLLM data...")
        with open(local_path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    row = json.loads(line)
                    all_rows.append({"source": "AgriLLM-local", "messages": row["messages"]})
        print(f"  ✅ Local data: {len(all_rows) - prev:,} rows")

    # --- Dedup ---
    seen: set[str] = set()
    deduped: list[dict] = []
    for r in all_rows:
        key = r["messages"][1]["content"].strip().lower()[:200]
        if key not in seen:
            seen.add(key)
            deduped.append(r)
    all_rows = deduped

    # --- Split ---
    random.shuffle(all_rows)
    val_size = max(500, int(len(all_rows) * 0.03))
    val_rows = all_rows[:val_size]
    train_rows = all_rows[val_size:]

    # --- Write ---
    OUT.mkdir(parents=True, exist_ok=True)
    for name, rows in [("train", train_rows), ("val", val_rows)]:
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    sources = Counter(r["source"] for r in train_rows)
    print(f"\n📊 Dataset Summary:")
    print(f"   Total (deduped): {len(all_rows):,}")
    print(f"   Train: {len(train_rows):,}")
    print(f"   Val:   {len(val_rows):,}")
    print(f"   By source: {dict(sources)}")
    print(f"   Written to {OUT}/")


if __name__ == "__main__":
    main()
