"""
Build a retrieval index over the agricultural knowledge base so answers are grounded
in your documents (Q&A pairs, crop profiles, technical PDF chunks).

Reads  : data/processed/all_v4_ingested_documents.jsonl   (override with --input)
Writes : data/rag/embeddings.npy, data/rag/meta.jsonl

Embedding model: intfloat/multilingual-e5-small (Arabic / French / English, runs on CPU).

Run:
    python scripts/build_rag_index.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EMBED_MODEL = "intfloat/multilingual-e5-small"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", nargs="+", default=["data/processed/all_v4_ingested_documents.jsonl"])
    ap.add_argument("--out-dir", default="data/rag")
    ap.add_argument("--model", default=EMBED_MODEL)
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()

    from sentence_transformers import SentenceTransformer

    docs = []
    for p in args.input:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                d = json.loads(line)
                text = d.get("clean_text", "").strip()
                if len(text) < 40:
                    continue
                docs.append(
                    {
                        "doc_id": d.get("doc_id"),
                        "title": d.get("title", ""),
                        "language": d.get("language", ""),
                        "source": d.get("source_url", ""),
                        "text": text,
                    }
                )
    print(f"{len(docs)} documents to index")

    model = SentenceTransformer(args.model)
    emb = model.encode(
        ["passage: " + d["text"][:2000] for d in docs],
        batch_size=args.batch,
        normalize_embeddings=True,
        show_progress_bar=True,
    ).astype("float32")

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "embeddings.npy", emb)
    with open(out / "meta.jsonl", "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"Saved {emb.shape} to {out}/")


if __name__ == "__main__":
    main()
