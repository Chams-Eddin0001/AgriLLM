"""
Build the supervised fine-tuning (chat) dataset from the Q&A documents already
ingested into data/processed/.

Reads  : data/processed/train.jsonl, data/processed/val.jsonl   (test.jsonl is NOT touched)
Writes : data/sft/train.jsonl, data/sft/val.jsonl               ({"messages": [...], "lang": ...})

Only Q&A documents are used (clean_text starts with "Question:", "Question :" or "سؤال:").
Crop profiles and PDF chunks go to the RAG index instead (scripts/build_rag_index.py).

Run:
    python scripts/prepare_sft_data.py
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path

PROCESSED = Path("data/processed")
OUT = Path("data/sft")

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

QA_RE = re.compile(
    r"^(?:Question\s*:|سؤال\s*:)\s*(?P<q>.+?)\n(?:Answer\s*:|Réponse\s*:|جواب\s*:)\s*(?P<a>.+)$",
    re.S,
)


def load_qa(path: Path) -> list[dict]:
    rows = []
    if not path.exists():
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            m = QA_RE.match(d.get("clean_text", "").strip())
            if not m:
                continue
            lang = d.get("language", "en")
            if lang not in SYSTEM_PROMPTS:
                lang = "en"  # 'tn' and unknown fall back to the MSA prompt below
            if d.get("language") == "tn":
                lang = "ar"
            rows.append(
                {
                    "lang": lang,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPTS[lang]},
                        {"role": "user", "content": m["q"].strip()},
                        {"role": "assistant", "content": m["a"].strip()},
                    ],
                }
            )
    return rows


def write(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    random.seed(42)
    train = load_qa(PROCESSED / "train.jsonl")
    val = load_qa(PROCESSED / "val.jsonl")

    # Dedup on question text, and make sure no val question leaks into train.
    seen_val = {r["messages"][1]["content"] for r in val}
    seen, dedup = set(), []
    for r in train:
        q = r["messages"][1]["content"]
        if q in seen or q in seen_val:
            continue
        seen.add(q)
        dedup.append(r)
    train = dedup

    # Val set from the existing split is tiny/empty for QA -> carve 5% off train if needed.
    if len(val) < 30:
        random.shuffle(train)
        k = max(30, int(len(train) * 0.05))
        val, train = val + train[:k], train[k:]

    random.shuffle(train)
    write(train, OUT / "train.jsonl")
    write(val, OUT / "val.jsonl")

    by_lang: dict[str, int] = {}
    for r in train:
        by_lang[r["lang"]] = by_lang.get(r["lang"], 0) + 1
    print(f"train={len(train)} val={len(val)}  by_lang={by_lang}")
    print(f"written to {OUT}/")


if __name__ == "__main__":
    main()
