"""
Ingest REAL documents with honest provenance.

You put text files in data/raw/ and describe each one in data/raw/manifest.jsonl.
Nothing is invented: a document is only accepted if its source URL and license are
filled in by you, and the license is in the approved list (agrillm.data.corpus).

manifest.jsonl — one JSON object per line, for example:
{"file": "olive/inrae_olive_guide.txt", "doc_id": "INRAE-OLIVE-001",
 "title": "Conduite de l'olivier", "source_id": "SRC-05",
 "source_url": "https://hal.science/hal-XXXXXXX", "publisher": "INRAE",
 "license": "CC-BY-4.0", "language": "fr", "crops": ["olive"],
 "subject_category": "crop_cultivation", "collection_date": "2026-11-15"}

"file" is relative to data/raw/. "language" is one of ar | tn | fr | en.

Usage:
    python scripts/ingest_real_data.py
    python scripts/ingest_real_data.py --raw-dir data/raw --out-dir data/processed
Then retrain the tokenizer (scripts/train_tokenizer.py) and train (scripts/train.py).

Splits are by DOCUMENT. For big documents, consider splitting them into sections first
so each split gets enough text.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agrillm.data.corpus import CorpusPipeline

REQUIRED = ("file", "doc_id", "source_url", "license", "language")


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest real documents from data/raw via manifest")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--manifest", default=None, help="default: <raw-dir>/manifest.jsonl")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--report", default="data/evaluation/corpus_report.json")
    ap.add_argument("--train", type=float, default=0.90)
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--test", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    raw_dir = Path(args.raw_dir)
    manifest = Path(args.manifest) if args.manifest else raw_dir / "manifest.jsonl"
    if not manifest.exists():
        sys.exit(f"Manifest not found: {manifest}\nSee this script's docstring for the format.")

    pipeline = CorpusPipeline(min_char_length=200, near_dedup_threshold=0.85)
    accepted = rejected = 0

    with open(manifest, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(f"  ✗ line {line_no}: invalid JSON ({e})")
                rejected += 1
                continue

            missing = [k for k in REQUIRED if not str(rec.get(k, "")).strip()]
            if missing:
                print(f"  ✗ line {line_no} ({rec.get('doc_id', '?')}): missing {missing}")
                rejected += 1
                continue

            path = raw_dir / rec["file"]
            if not path.exists():
                print(f"  ✗ {rec['doc_id']}: file not found: {path}")
                rejected += 1
                continue

            rec["text"] = path.read_text(encoding="utf-8")
            ok, reason = pipeline.ingest_record(rec)
            if ok:
                accepted += 1
                print(f"  ✓ {rec['doc_id']} [{rec['language']}]")
            else:
                rejected += 1
                print(f"  ✗ {rec['doc_id']}: {reason}")

    if accepted == 0:
        sys.exit("No documents accepted. Nothing written.")

    splits = pipeline.split_dataset(args.train, args.val, args.test, seed=args.seed)
    out_dir = Path(args.out_dir)
    for name, docs in splits.items():
        pipeline.save_jsonl(docs, out_dir / f"{name}.jsonl")
        print(f"  {name}: {len(docs)} docs, {sum(d.word_count for d in docs):,} words")
    pipeline.save_jsonl(pipeline.documents, out_dir / "corpus_clean_all.jsonl")

    report = pipeline.generate_report()
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    total_words = report["summary"]["total_words"]
    print(f"\nAccepted {accepted}, rejected {rejected}. Total words: {total_words:,}")
    if total_words < 500_000:
        print("Note: this is still a small corpus. Expect weak generation quality.")
    print("Next: python scripts/train_tokenizer.py  ->  python scripts/train.py --config configs/research.json")


if __name__ == "__main__":
    main()
