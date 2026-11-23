"""
AgriLLM Corpus Pipeline

Handles:
1. Document ingestion and schema validation.
2. License validation against an approved open-license registry.
3. Language identification with explicit uncertainty handling.
4. Exact deduplication via SHA-256 fingerprinting.
5. Near-duplicate detection using character/word n-gram Jaccard / MinHash.
6. Train / Validation / Test document-level splitting (zero leakage).
7. Rejection logging and comprehensive corpus reporting.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional, Any

from agrillm.data.normalizer import MultilingualNormalizer, LanguageCode


# Approved open licenses for pretraining and tokenizer training
APPROVED_LICENSES = {
    "CC0",
    "CC0-1.0",
    "CC-BY",
    "CC-BY-1.0",
    "CC-BY-2.0",
    "CC-BY-2.5",
    "CC-BY-3.0",
    "CC-BY-3.0 IGO",
    "CC-BY-4.0",
    "CC-BY-SA",
    "CC-BY-SA-3.0",
    "CC-BY-SA-4.0",
    "CC-BY-NC",
    "CC-BY-NC-3.0",
    "CC-BY-NC-4.0",
    "CC-BY-NC-SA",
    "CC-BY-NC-SA-3.0",
    "CC-BY-NC-SA-4.0",
    "Open Data Commons Public Domain (PDDL)",
    "Open Data Commons Attribution (ODC-By)",
    "Open Database License (ODbL)",
    "Etalab-2.0",
    "Public Domain",
    "Government Open Data",
    "CreativeML Open RAIL-M",
}

# Supported crops for metadata tagging
KNOWN_CROPS = {"olive", "tomato", "wheat", "potato", "citrus"}


@dataclass
class DocumentMetadata:
    """Document record with complete provenance and tracking information."""
    doc_id: str
    title: str
    source_id: str
    source_url: str
    publisher: str
    license: str
    language: str  # 'ar', 'tn', 'fr', 'en', or 'uncertain'
    crops: list[str] = field(default_factory=list)
    subject_category: str = "general_agriculture"
    collection_date: str = "2026-11-01"
    sha256_raw: str = ""
    sha256_clean: str = ""
    raw_text: str = ""
    clean_text: str = ""
    word_count: int = 0
    char_count: int = 0
    is_uncertain_lang: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DocumentMetadata":
        return cls(**data)


@dataclass
class RejectionRecord:
    """Tracks documents rejected during ingestion with explicit reasons."""
    doc_id: str
    title: str
    source_url: str
    license: str
    reason: str  # e.g., 'disallowed_license', 'missing_metadata', 'empty_text', 'too_short'
    details: str = ""


class LanguageIdentifier:
    """Heuristic language identifier with explicit uncertainty thresholding."""

    # Arabic script Unicode range
    ARABIC_CHAR_PATTERN = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")

    # Distinctive Tunisian Derja lexical markers (in Arabic script)
    TUNISIAN_MARKERS = {
        "باش", "برشا", "برشة", "فماش", "فما", "قاعد", "متاع", "ديما", "شكون",
        "شنوة", "علاش", "وقتاش", "كيمة", "هكا", "توة", "توا", "السنة", "الغلة",
        "الصابة", "الحلوف", "الزيتونة", "الحارة", "باهي", "باهية", "يزي",
        "نجموش", "تنجم", "مافماش", "نداويو", "نخدمو", "نحبو"
    }

    # Common French stopwords and markers
    FRENCH_STOPWORDS = {
        "le", "la", "les", "un", "une", "des", "du", "de", "d'", "l'", "dans",
        "pour", "avec", "sur", "par", "est", "sont", "cette", "ces", "qui",
        "que", "aux", "en", "au", "et", "ou", "mais", "comme", "leur", "agricole"
    }

    # Common English stopwords and markers
    ENGLISH_STOPWORDS = {
        "the", "a", "an", "and", "or", "in", "on", "at", "to", "for", "with",
        "by", "from", "is", "are", "was", "were", "this", "that", "these",
        "those", "crop", "plant", "soil", "disease", "irrigation", "yield"
    }

    @classmethod
    def detect(cls, text: str) -> tuple[str, bool]:
        """Detect language with confidence score.
        
        Returns:
            (language_code, is_uncertain)
            language_code in {'ar', 'tn', 'fr', 'en', 'uncertain'}
        """
        if not text or len(text.strip()) < 10:
            return "uncertain", True

        # Count Arabic vs Latin characters
        arabic_chars = len(cls.ARABIC_CHAR_PATTERN.findall(text))
        latin_chars = sum(1 for c in text if ("a" <= c <= "z" or "A" <= c <= "Z" or c in "éèêëàâîïôùûçÉÈÊËÀÂÎÏÔÙÛÇ"))
        total_alpha = arabic_chars + latin_chars

        if total_alpha == 0:
            return "uncertain", True

        arabic_ratio = arabic_chars / total_alpha
        words = set(re.findall(r"\b\w+\b", text.lower()))

        # Arabic script branch
        if arabic_ratio >= 0.70:
            # Check for Tunisian dialect markers
            matched_tn = words.intersection(cls.TUNISIAN_MARKERS)
            if len(matched_tn) >= 2 or (len(words) < 20 and len(matched_tn) >= 1):
                return "tn", False
            return "ar", False

        # Latin script branch
        if arabic_ratio <= 0.30:
            fr_matches = len(words.intersection(cls.FRENCH_STOPWORDS))
            en_matches = len(words.intersection(cls.ENGLISH_STOPWORDS))

            if fr_matches == 0 and en_matches == 0:
                return "uncertain", True

            total_matches = fr_matches + en_matches
            if fr_matches / total_matches > 0.65:
                return "fr", False
            elif en_matches / total_matches > 0.65:
                return "en", False
            else:
                return "uncertain", True

        # Heavily mixed script (code-switching or bilingual headers)
        return "uncertain", True


class CorpusPipeline:
    """End-to-end data processing, deduplication, and corpus management pipeline."""

    def __init__(
        self,
        min_char_length: int = 50,
        near_dedup_threshold: float = 0.85,
        normalizer: Optional[MultilingualNormalizer] = None,
    ):
        self.min_char_length = min_char_length
        self.near_dedup_threshold = near_dedup_threshold
        self.normalizer = normalizer or MultilingualNormalizer()
        
        self.documents: list[DocumentMetadata] = []
        self.rejected_records: list[RejectionRecord] = []
        self.seen_sha256: set[str] = set()
        self.exact_duplicate_count: int = 0
        self.near_duplicate_count: int = 0
        # doc_id -> 5-shingle set, so near-dup checks do not recompute shingles for every pair
        self._shingle_cache: dict[str, set[str]] = {}

    @staticmethod
    def compute_sha256(text: str) -> str:
        """Compute SHA-256 hash digest of a string."""
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    @staticmethod
    def get_shingles(text: str, k: int = 4) -> set[str]:
        """Generate character k-shingles for Jaccard similarity."""
        text_clean = re.sub(r"\s+", " ", text).strip().lower()
        if len(text_clean) < k:
            return {text_clean}
        return {text_clean[i:i + k] for i in range(len(text_clean) - k + 1)}

    @classmethod
    def jaccard_similarity(cls, set_a: set[str], set_b: set[str]) -> float:
        """Compute Jaccard similarity between two sets."""
        if not set_a and not set_b:
            return 1.0
        if not set_a or not set_b:
            return 0.0
        intersection = len(set_a.intersection(set_b))
        union = len(set_a.union(set_b))
        return intersection / union

    def validate_license(self, license_str: str) -> bool:
        """Check if license belongs to the approved open-license registry."""
        if not license_str:
            return False
        clean_lic = license_str.strip()
        # Direct match or begins with an approved prefix (e.g., CC BY variants)
        return any(clean_lic.lower() == approved.lower() or clean_lic.lower().startswith(approved.lower())
                   for approved in APPROVED_LICENSES)

    def ingest_record(self, raw_record: dict[str, Any]) -> tuple[bool, Optional[str]]:
        """Ingest, validate, normalize, and deduplicate a document record.
        
        Returns:
            (success, rejection_or_duplicate_reason)
        """
        doc_id = str(raw_record.get("doc_id", "")).strip()
        title = str(raw_record.get("title", "")).strip()
        source_url = str(raw_record.get("source_url", "")).strip()
        license_str = str(raw_record.get("license", "")).strip()
        raw_text = str(raw_record.get("raw_text", raw_record.get("text", "")))

        # Rule 1: Check mandatory fields
        if not doc_id:
            rec = RejectionRecord(doc_id="MISSING", title=title, source_url=source_url,
                                  license=license_str, reason="missing_doc_id")
            self.rejected_records.append(rec)
            return False, "missing_doc_id"

        if not raw_text or len(raw_text.strip()) == 0:
            rec = RejectionRecord(doc_id=doc_id, title=title, source_url=source_url,
                                  license=license_str, reason="empty_text")
            self.rejected_records.append(rec)
            return False, "empty_text"

        if len(raw_text.strip()) < self.min_char_length:
            rec = RejectionRecord(doc_id=doc_id, title=title, source_url=source_url,
                                  license=license_str, reason="too_short",
                                  details=f"Length {len(raw_text.strip())} < {self.min_char_length}")
            self.rejected_records.append(rec)
            return False, "too_short"

        # Rule 2: Strict license check
        if not self.validate_license(license_str):
            rec = RejectionRecord(doc_id=doc_id, title=title, source_url=source_url,
                                  license=license_str, reason="incompatible_or_unknown_license",
                                  details=f"License '{license_str}' is not in approved registry.")
            self.rejected_records.append(rec)
            return False, "incompatible_or_unknown_license"

        # Step 3: Compute raw hash
        sha_raw = self.compute_sha256(raw_text)

        # Step 4: Language identification (or validation against provided tag)
        provided_lang = raw_record.get("language", "").strip().lower()
        detected_lang, is_uncertain = LanguageIdentifier.detect(raw_text)

        if provided_lang in ("ar", "tn", "fr", "en"):
            effective_lang = provided_lang
        elif detected_lang != "uncertain":
            effective_lang = detected_lang
        else:
            effective_lang = "uncertain"
            is_uncertain = True

        # Step 5: Normalize text (preserving original text in raw_text)
        clean_text = self.normalizer.normalize(raw_text, language=effective_lang)
        sha_clean = self.compute_sha256(clean_text)

        # Step 6: Exact deduplication
        if sha_clean in self.seen_sha256:
            self.exact_duplicate_count += 1
            rec = RejectionRecord(doc_id=doc_id, title=title, source_url=source_url,
                                  license=license_str, reason="exact_duplicate",
                                  details=f"SHA-256 collision: {sha_clean}")
            self.rejected_records.append(rec)
            return False, "exact_duplicate"

        # Step 7: Near-duplicate check against existing documents
        if self.near_dedup_threshold < 1.0 and len(self.documents) > 0:
            new_shingles = self.get_shingles(clean_text, k=5)
            for existing in self.documents:
                # Compare only documents of similar length (+- 30%)
                len_ratio = len(clean_text) / (len(existing.clean_text) or 1)
                if 0.7 <= len_ratio <= 1.3:
                    exist_shingles = self._shingle_cache.get(existing.doc_id)
                    if exist_shingles is None:
                        exist_shingles = self.get_shingles(existing.clean_text, k=5)
                        self._shingle_cache[existing.doc_id] = exist_shingles
                    sim = self.jaccard_similarity(new_shingles, exist_shingles)
                    if sim >= self.near_dedup_threshold:
                        self.near_duplicate_count += 1
                        rec = RejectionRecord(
                            doc_id=doc_id, title=title, source_url=source_url,
                            license=license_str, reason="near_duplicate",
                            details=f"Jaccard similarity {sim:.3f} >= {self.near_dedup_threshold} with {existing.doc_id}"
                        )
                        self.rejected_records.append(rec)
                        return False, "near_duplicate"

        # Step 8: Crop tag normalization
        crops = raw_record.get("crops", [])
        if isinstance(crops, str):
            crops = [c.strip().lower() for c in crops.split(",")]
        crops = [c for c in crops if c in KNOWN_CROPS]

        # Step 9: Register accepted document
        self.seen_sha256.add(sha_clean)
        words = clean_text.split()
        doc = DocumentMetadata(
            doc_id=doc_id,
            title=title or "Untitled Document",
            source_id=raw_record.get("source_id", "SRC-UNKNOWN"),
            source_url=source_url,
            publisher=raw_record.get("publisher", "Unknown Publisher"),
            license=license_str,
            language=effective_lang,
            crops=crops,
            subject_category=raw_record.get("subject_category", "general_agriculture"),
            collection_date=raw_record.get("collection_date", "2026-11-01"),
            sha256_raw=sha_raw,
            sha256_clean=sha_clean,
            raw_text=raw_text,
            clean_text=clean_text,
            word_count=len(words),
            char_count=len(clean_text),
            is_uncertain_lang=is_uncertain,
        )
        self.documents.append(doc)
        return True, None

    def split_dataset(
        self,
        train_ratio: float = 0.90,
        val_ratio: float = 0.05,
        test_ratio: float = 0.05,
        seed: int = 42,
    ) -> dict[str, list[DocumentMetadata]]:
        """Split documents into train, validation, and test sets at DOCUMENT level.
        
        Zero data leakage: Each document appears in exactly one partition.
        """
        assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

        # Group by language to ensure proportional split across languages
        lang_groups: dict[str, list[DocumentMetadata]] = {}
        for doc in self.documents:
            lang_groups.setdefault(doc.language, []).append(doc)

        train_docs: list[DocumentMetadata] = []
        val_docs: list[DocumentMetadata] = []
        test_docs: list[DocumentMetadata] = []

        rng = random.Random(seed)
        for lang, docs in lang_groups.items():
            shuffled = docs.copy()
            rng.shuffle(shuffled)
            n = len(shuffled)
            n_train = max(1, int(round(n * train_ratio)))
            n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
            # remainder to test
            train_part = shuffled[:n_train]
            val_part = shuffled[n_train:n_train + n_val]
            test_part = shuffled[n_train + n_val:]
            
            # If test is empty and we have enough docs, move 1 from train
            if len(test_part) == 0 and len(train_part) > 2:
                test_part.append(train_part.pop())

            train_docs.extend(train_part)
            val_docs.extend(val_part)
            test_docs.extend(test_part)

        # Verify zero leakage
        train_ids = {d.doc_id for d in train_docs}
        val_ids = {d.doc_id for d in val_docs}
        test_ids = {d.doc_id for d in test_docs}

        assert len(train_ids.intersection(val_ids)) == 0, "Leakage between train and val!"
        assert len(train_ids.intersection(test_ids)) == 0, "Leakage between train and test!"
        assert len(val_ids.intersection(test_ids)) == 0, "Leakage between val and test!"

        return {"train": train_docs, "val": val_docs, "test": test_docs}

    def save_jsonl(self, docs: list[DocumentMetadata], path: str | Path) -> None:
        """Save document list as JSONL."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            for doc in docs:
                f.write(json.dumps(doc.to_dict(), ensure_ascii=False) + "\n")

    def generate_report(self) -> dict[str, Any]:
        """Generate a complete statistical report of the ingested corpus."""
        total_docs = len(self.documents)
        total_words = sum(d.word_count for d in self.documents)
        total_chars = sum(d.char_count for d in self.documents)

        # Language distribution
        lang_counts: dict[str, int] = {}
        for d in self.documents:
            lang_counts[d.language] = lang_counts.get(d.language, 0) + 1

        # License distribution
        license_counts: dict[str, int] = {}
        for d in self.documents:
            license_counts[d.license] = license_counts.get(d.license, 0) + 1

        # Source distribution
        source_counts: dict[str, int] = {}
        for d in self.documents:
            source_counts[d.source_id] = source_counts.get(d.source_id, 0) + 1

        # Crop distribution
        crop_counts: dict[str, int] = {}
        for d in self.documents:
            for crop in d.crops:
                crop_counts[crop] = crop_counts.get(crop, 0) + 1

        # Rejection reasons
        rejection_reasons: dict[str, int] = {}
        for r in self.rejected_records:
            rejection_reasons[r.reason] = rejection_reasons.get(r.reason, 0) + 1

        return {
            "summary": {
                "total_accepted_documents": total_docs,
                "total_words": total_words,
                "total_characters": total_chars,
                "exact_duplicates_rejected": self.exact_duplicate_count,
                "near_duplicates_rejected": self.near_duplicate_count,
                "total_rejected_records": len(self.rejected_records),
            },
            "language_distribution": lang_counts,
            "license_distribution": license_counts,
            "source_distribution": source_counts,
            "crop_distribution": crop_counts,
            "rejections_by_reason": rejection_reasons,
        }
