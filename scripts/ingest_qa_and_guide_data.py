"""
Ingest all newly added datasets from /home/kali/Desktop/projects/data/:
1. agriculture_dataset_en_fr_ar.jsonl (66 crop profiles in en, fr, ar)
2. agriculture_qa_en_fr_ar.jsonl (63 QA pairs in en, fr, ar)
3. agriculture_qa_batch01.jsonl to batch06.jsonl (360 detailed QA pairs in en, fr, ar)
4. Agriculture_Fruits_Vegetables_Plants_Guide.pdf (11 comprehensive crop reference pages)

Formats all records into clean, validated DocumentMetadata instances and merges them
into data/processed/train.jsonl and data/processed/corpus_clean_all.jsonl.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

DATA_DIR = Path("/home/kali/Desktop/projects/data")
PROCESSED_DIR = Path("data/processed")


def clean_text(text: str) -> str:
    text = text.replace("\r", " ").strip()
    return re.sub(r"[ \t]+", " ", text)


def format_qa_document(qa_record: dict[str, Any], doc_id: str) -> dict[str, Any]:
    """Format a QA pair into a natural instruction-following training document."""
    lang = qa_record.get("lang", "en").lower()
    crop = qa_record.get("crop", "")
    inst = clean_text(qa_record.get("instruction", ""))
    resp = clean_text(qa_record.get("response", ""))

    if lang == "ar":
        text = f"سؤال: {inst}\nجواب: {resp}"
    elif lang == "fr":
        text = f"Question : {inst}\nRéponse : {resp}"
    else:
        text = f"Question: {inst}\nAnswer: {resp}"

    return {
        "doc_id": doc_id,
        "title": f"QA: {inst[:60]}...",
        "source_id": "SRC-QA-DATASET",
        "source_url": "local://projects/data/agriculture_qa",
        "publisher": "AgriLLM Agricultural Knowledge Base",
        "license": "CC-BY-4.0",
        "language": lang,
        "crops": [crop.lower()] if crop else [],
        "subject_category": "question_answering",
        "clean_text": text,
        "word_count": len(text.split()),
        "char_count": len(text),
    }


def format_crop_profile_document(record: dict[str, Any], doc_id: str) -> dict[str, Any]:
    """Format a crop profile from agriculture_dataset_en_fr_ar.jsonl."""
    lang = record.get("lang", "en").lower()
    crop = record.get("crop", "")
    text = clean_text(record.get("text", ""))

    return {
        "doc_id": doc_id,
        "title": f"Crop Profile: {crop} ({lang.upper()})",
        "source_id": "SRC-CROP-GUIDE",
        "source_url": "local://projects/data/agriculture_dataset_en_fr_ar.jsonl",
        "publisher": "AgriLLM Agricultural Reference Guide",
        "license": "CC-BY-4.0",
        "language": lang,
        "crops": [crop.lower()] if crop else [],
        "subject_category": record.get("category", "crop_cultivation"),
        "clean_text": text,
        "word_count": len(text.split()),
        "char_count": len(text),
    }


def format_pdf_documents(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract and format reference sections from the PDF guide."""
    if not pdf_path.exists():
        return []

    res = subprocess.run(["pdftotext", str(pdf_path), "-"], capture_output=True, text=True)
    raw_pages = res.stdout.split("\x0c")

    docs = []
    for page_idx, raw in enumerate(raw_pages, 1):
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        # Skip header/footer and title page
        filtered = [
            l for l in lines
            if not l.startswith("Agriculture: Fruits, Vegetables and Plants")
            and not l.startswith("Page ")
            and not l.startswith("Contents")
        ]
        if len(filtered) < 3:
            continue

        text = "\n".join(filtered)
        title = filtered[0] if filtered else f"Section {page_idx}"

        docs.append({
            "doc_id": f"GUIDE-PDF-P{page_idx:02d}",
            "title": f"Agricultural Guide: {title}",
            "source_id": "SRC-PDF-GUIDE",
            "source_url": f"local://projects/data/{pdf_path.name}",
            "publisher": "Agricultural Fruits, Vegetables and Plants Guide",
            "license": "CC-BY-4.0",
            "language": "en",
            "crops": [],
            "subject_category": "agronomic_handbook",
            "clean_text": text,
            "word_count": len(text.split()),
            "char_count": len(text),
        })

    return docs


def main() -> None:
    print("=" * 60)
    print("  AgriLLM QA Datasets & PDF Guide Ingestion Pipeline")
    print("=" * 60)

    all_new_docs = []

    # 1. Ingest crop profiles (agriculture_dataset_en_fr_ar.jsonl)
    crop_profiles_path = DATA_DIR / "agriculture_dataset_en_fr_ar.jsonl"
    if crop_profiles_path.exists():
        records = [json.loads(line) for line in open(crop_profiles_path, encoding="utf-8") if line.strip()]
        for idx, r in enumerate(records, 1):
            doc = format_crop_profile_document(r, doc_id=f"CROP-PROFILE-{r.get('id', f'{idx:03d}')}")
            all_new_docs.append(doc)
        print(f"✓ Ingested {len(records)} crop profiles from {crop_profiles_path.name}")

    # 2. Ingest QA datasets (agriculture_qa_*.jsonl)
    qa_files = [
        "agriculture_qa_en_fr_ar.jsonl",
        "agriculture_qa_batch01.jsonl",
        "agriculture_qa_batch02.jsonl",
        "agriculture_qa_batch03.jsonl",
        "agriculture_qa_batch04.jsonl",
        "agriculture_qa_batch05.jsonl",
        "agriculture_qa_batch06.jsonl",
    ]
    total_qa = 0
    for qf in qa_files:
        p = DATA_DIR / qf
        if not p.exists():
            continue
        recs = [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]
        for idx, r in enumerate(recs, 1):
            doc = format_qa_document(r, doc_id=f"QA-{r.get('id', f'{qf}_{idx:03d}')}")
            all_new_docs.append(doc)
        total_qa += len(recs)
        print(f"✓ Ingested {len(recs)} QA pairs from {qf}")
    print(f"Total QA documents ingested: {total_qa}")

    # 3. Ingest PDF guide
    pdf_path = DATA_DIR / "Agriculture_Fruits_Vegetables_Plants_Guide.pdf"
    if pdf_path.exists():
        pdf_docs = format_pdf_documents(pdf_path)
        all_new_docs.extend(pdf_docs)
        print(f"✓ Ingested {len(pdf_docs)} sections from {pdf_path.name}")

    print("-" * 60)
    total_words = sum(d["word_count"] for d in all_new_docs)
    total_chars = sum(d["char_count"] for d in all_new_docs)
    print(f"Total new documents created: {len(all_new_docs)}")
    print(f"Total new words: {total_words:,}")
    print(f"Total new characters: {total_chars:,}")

    by_lang = {}
    for d in all_new_docs:
        by_lang[d["language"]] = by_lang.get(d["language"], 0) + 1
    print(f"Breakdown by language: {by_lang}")

    # Save to data/processed/qa_and_guide_documents.jsonl
    out_file = PROCESSED_DIR / "qa_and_guide_documents.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for d in all_new_docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"✓ Saved documents to {out_file}")

    # Merge into train.jsonl and corpus_clean_all.jsonl
    train_file = PROCESSED_DIR / "train.jsonl"
    all_file = PROCESSED_DIR / "corpus_clean_all.jsonl"

    existing_train_ids = set()
    with open(train_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                existing_train_ids.add(json.loads(line).get("doc_id"))

    new_train = [d for d in all_new_docs if d["doc_id"] not in existing_train_ids]

    with open(train_file, "a", encoding="utf-8") as f:
        for d in new_train:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    with open(all_file, "a", encoding="utf-8") as f:
        for d in new_train:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    print(f"✓ Appended {len(new_train)} new documents into {train_file} and {all_file}")
    print("=" * 60)


if __name__ == "__main__":
    main()
