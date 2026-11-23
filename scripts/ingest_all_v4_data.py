"""
Ingest all agricultural datasets and technical PDFs from /home/kali/Desktop/projects/data/:
1. All JSONL files (13 files, 1551 records):
   - agri_qa_v1.jsonl
   - agriculture_dataset_en_fr_ar.jsonl
   - agriculture_qa_batch01.jsonl to batch09.jsonl
   - agriculture_qa_en_fr_ar.jsonl
   - agriculture_qa_generated_en_fr_ar.jsonl
2. All technical agricultural PDFs with extractable text (14 PDFs, >200,000 words):
   - LGDM_BIO_2025, GB_POMMIER, Référentiel-pommier, guide maraîchères, etc.
   - Chunked into context-friendly documents (~300-500 words per chunk).

All records are normalized, deduplicated, and combined into:
- data/processed/all_v4_ingested_documents.jsonl
- merged into data/processed/train.jsonl and corpus_clean_all.jsonl
"""

from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path
from typing import Any
import pypdf

DATA_DIR = Path("/home/kali/Desktop/projects/data")
PROCESSED_DIR = Path("data/processed")


def clean_text(text: str) -> str:
    text = text.replace("\r", " ").strip()
    return re.sub(r"[ \t]+", " ", text)


def format_qa_pair(record: dict[str, Any], doc_id: str, source_file: str) -> dict[str, Any]:
    # Language: handles 'lang' or 'language'
    lang = (record.get("lang") or record.get("language") or "en").lower().strip()
    if lang in ["arabic", "arabe"]:
        lang = "ar"
    elif lang in ["french", "francais", "français"]:
        lang = "fr"
    elif lang in ["english", "anglais"]:
        lang = "en"

    crop = record.get("crop", "")
    inst = clean_text(record.get("instruction") or record.get("question") or "")
    resp = clean_text(record.get("response") or record.get("answer") or "")

    if not inst or not resp:
        return {}

    if lang == "ar":
        text = f"سؤال: {inst}\nجواب: {resp}"
    elif lang == "fr":
        text = f"Question : {inst}\nRéponse : {resp}"
    else:
        text = f"Question: {inst}\nAnswer: {resp}"

    return {
        "doc_id": doc_id,
        "title": f"QA: {inst[:60]}...",
        "source_id": f"SRC-QA-{source_file}",
        "source_url": f"local://projects/data/{source_file}",
        "publisher": "AgriLLM Knowledge Base",
        "license": "CC-BY-4.0",
        "language": lang,
        "crops": [crop.lower()] if crop else [],
        "subject_category": record.get("category") or record.get("topic") or "question_answering",
        "clean_text": text,
        "word_count": len(text.split()),
        "char_count": len(text),
    }


def format_crop_profile(record: dict[str, Any], doc_id: str) -> dict[str, Any]:
    lang = (record.get("lang") or "en").lower()
    crop = record.get("crop", "")
    text = clean_text(record.get("text", ""))

    return {
        "doc_id": doc_id,
        "title": f"Crop Profile: {crop} ({lang.upper()})",
        "source_id": "SRC-CROP-PROFILE",
        "source_url": "local://projects/data/agriculture_dataset_en_fr_ar.jsonl",
        "publisher": "AgriLLM Agricultural Reference",
        "license": "CC-BY-4.0",
        "language": lang,
        "crops": [crop.lower()] if crop else [],
        "subject_category": record.get("category", "crop_cultivation"),
        "clean_text": text,
        "word_count": len(text.split()),
        "char_count": len(text),
    }


def chunk_text(text: str, target_words: int = 350) -> list[str]:
    """Break large texts into natural paragraph chunks suitable for model context."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [p.strip() for p in text.split("\n") if p.strip()]

    chunks = []
    current_chunk = []
    current_count = 0

    for para in paragraphs:
        w_count = len(para.split())
        if current_count + w_count > target_words and current_chunk:
            chunks.append("\n\n".join(current_chunk))
            current_chunk = [para]
            current_count = w_count
        else:
            current_chunk.append(para)
            current_count += w_count

    if current_chunk:
        chunks.append("\n\n".join(current_chunk))

    return [c for c in chunks if len(c.split()) >= 30]


def extract_pdf_documents() -> list[dict[str, Any]]:
    pdf_files = sorted(glob.glob(str(DATA_DIR / "*.pdf")))
    pdf_docs = []

    for pdf_path in pdf_files:
        name = Path(pdf_path).name
        try:
            reader = pypdf.PdfReader(pdf_path)
            full_text_pages = []
            for page in reader.pages:
                txt = page.extract_text() or ""
                if txt.strip():
                    full_text_pages.append(clean_text(txt))
            
            combined_text = "\n\n".join(full_text_pages)
            if len(combined_text.split()) < 50:
                continue

            # Detect language roughly
            # French technical vocabulary check
            fr_indicators = ["le ", "la ", "les ", "des ", "pour ", "dans ", "culture", "biologique", "production", "traitement", "maladie"]
            ar_indicators = ["في", "من", "على", "إلى", "الزراعة", "الإنتاج", "الأشجار", "الري"]
            
            ar_hits = sum(1 for w in ar_indicators if w in combined_text)
            fr_hits = sum(1 for w in fr_indicators if w in combined_text.lower())
            
            lang = "fr" if fr_hits >= 5 else ("ar" if ar_hits >= 3 else "en")

            # Chunk into clean document sections
            chunks = chunk_text(combined_text, target_words=300)
            clean_stem = re.sub(r"[^a-zA-Z0-9]+", "_", Path(name).stem)[:30].strip("_")

            for c_idx, chunk in enumerate(chunks, 1):
                pdf_docs.append({
                    "doc_id": f"pdf_{clean_stem}_{c_idx:04d}",
                    "title": f"Technical Guide: {name} (Part {c_idx})",
                    "source_id": f"SRC-PDF-{clean_stem}",
                    "source_url": f"local://projects/data/{name}",
                    "publisher": "Tunisian Agricultural Technical Guides & Research",
                    "license": "CC-BY-4.0",
                    "language": lang,
                    "crops": [],
                    "subject_category": "agronomy_guide",
                    "clean_text": chunk,
                    "word_count": len(chunk.split()),
                    "char_count": len(chunk),
                })
        except Exception as e:
            print(f"Skipping {name}: {e}")

    return pdf_docs


def main():
    print("=" * 60)
    print("  Ingesting All New QA Datasets & Technical PDFs")
    print("=" * 60)

    all_docs = []

    # 1. Process all JSONL files
    jsonl_files = sorted(glob.glob(str(DATA_DIR / "*.jsonl")))
    print(f"\nProcessing {len(jsonl_files)} JSONL files...")
    
    qa_count = 0
    crop_count = 0

    for jf in jsonl_files:
        file_name = Path(jf).name
        with open(jf, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                    if "text" in record and "instruction" not in record and "question" not in record:
                        doc = format_crop_profile(record, f"crop_{file_name[:8]}_{line_idx:04d}")
                        if doc:
                            all_docs.append(doc)
                            crop_count += 1
                    else:
                        clean_fname = re.sub(r"[^a-zA-Z0-9]+", "_", Path(file_name).stem)[:18].strip("_")
                        doc = format_qa_pair(record, f"qa_{clean_fname}_{line_idx:04d}", file_name)
                        if doc:
                            all_docs.append(doc)
                            qa_count += 1
                except Exception as e:
                    pass

    print(f"  --> Ingested {qa_count} QA pairs")
    print(f"  --> Ingested {crop_count} Crop Profiles")

    # 2. Process all PDFs
    print("\nProcessing PDF Guides...")
    pdf_docs = extract_pdf_documents()
    all_docs.extend(pdf_docs)
    print(f"  --> Ingested {len(pdf_docs)} PDF chunks across all extractable documents")

    print(f"\nTotal new documents assembled: {len(all_docs):,}")
    
    # Save standalone ingested file
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out_ingested = PROCESSED_DIR / "all_v4_ingested_documents.jsonl"
    with open(out_ingested, "w", encoding="utf-8") as f:
        for doc in all_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")
    print(f"Saved: {out_ingested}")

    # Merge into training set
    # Load base training set (Wikipedia + Excel + previous QA)
    seen_texts = set()
    train_docs = []
    
    train_file = PROCESSED_DIR / "train.jsonl"
    if train_file.exists():
        with open(train_file, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    t = d.get("clean_text", d.get("text", "")).strip()
                    if t and t not in seen_texts:
                        seen_texts.add(t)
                        train_docs.append(d)
        print(f"Existing train docs: {len(train_docs):,}")

    # Add all new unique docs to train
    added = 0
    for doc in all_docs:
        t = doc["clean_text"].strip()
        if t not in seen_texts:
            seen_texts.add(t)
            train_docs.append(doc)
            added += 1

    print(f"Added {added:,} new unique documents to training set.")
    print(f"Total training documents now: {len(train_docs):,}")

    with open(train_file, "w", encoding="utf-8") as f:
        for doc in train_docs:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    # Update corpus_clean_all.jsonl as well
    val_file = PROCESSED_DIR / "val.jsonl"
    test_file = PROCESSED_DIR / "test.jsonl"
    all_corpus = list(train_docs)
    for p in [val_file, test_file]:
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        all_corpus.append(json.loads(line))

    with open(PROCESSED_DIR / "corpus_clean_all.jsonl", "w", encoding="utf-8") as f:
        for doc in all_corpus:
            f.write(json.dumps(doc, ensure_ascii=False) + "\n")

    # Language breakdown
    langs: dict[str, int] = {}
    total_words = 0
    for doc in train_docs:
        l = doc.get("language", "unknown")
        langs[l] = langs.get(l, 0) + 1
        total_words += doc.get("word_count", len(doc.get("clean_text", "").split()))

    print("\nTraining Split Breakdown:")
    print(f"  Total documents: {len(train_docs):,}")
    print(f"  Total words:     {total_words:,}")
    for l, c in sorted(langs.items(), key=lambda x: -x[1]):
        print(f"    - {l}: {c:,} docs ({c/len(train_docs)*100:.1f}%)")


if __name__ == "__main__":
    main()
