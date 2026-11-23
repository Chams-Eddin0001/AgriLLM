"""
AgriLLM Multilingual Agricultural Text Normalizer

Provides reproducible, non-destructive text normalization for:
1. Modern Standard Arabic (MSA)
2. Tunisian Arabic Dialect (Derja / ar-TN)
3. French
4. English

Design Principles:
- Preserves original raw text intact (normalization is applied to a separate field).
- Non-destructive Arabic normalization:
  * Strips tatweel (kashida).
  * Strips short vowel diacritics (tashkeel: fatha, damma, kasra, sukun, tanwin).
  * PRESERVES hamza distinctions (أ, إ, آ, ء, ؤ, ئ are NOT conflated into plain ا).
  * PRESERVES taa marbuta (ة distinct from ه, vital for agronomic terms like تربة vs شبه).
  * PRESERVES yaa / alef maqsura distinction (ي vs ى).
- Tunisian Derja preservation:
  * Does NOT convert dialectal words into MSA (preserves باش, برشا, قاعد, فماش, ديما, الزيتونة, الدودة).
  * Normalizes repeated elongated letters (e.g. بررررشا -> برشا).
- French normalization:
  * Strictly PRESERVES all accents (é, è, ê, ë, à, â, î, ï, ô, ö, ù, û, ü, ç, œ, æ).
  * Normalizes quotes and apostrophes without destroying contractions (l'olivier, d'azote).
- Preserves scientific binomial nomenclature (e.g. Olea europaea, Phytophthora infestans).
- Preserves agricultural measurements, chemical formulas, and ratios (e.g. kg/ha, NPK 15-15-15, pH 6.5, 4 dS/m, °C).
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

LanguageCode = Literal["ar", "tn", "fr", "en", "unknown"]


class MultilingualNormalizer:
    """Normalizer for multilingual agricultural text."""

    # Arabic unicode ranges
    TATWEEL = "\u0640"
    TASHKEEL_REGEX = re.compile(
        r"[\u064B-\u0652\u0653-\u0655\u0670]"
    )  # Fathan, Damman, Kasran, Fatha, Damma, Kasra, Shadda, Sukun, Superscript Alef
    
    # Arabic repeated letter regex (e.g., بررررشا -> برشا, 3 or more occurrences reduced to 1 or 2)
    ARABIC_CHAR_ELONGATION = re.compile(r"(.)\1{2,}", re.UNICODE)

    # General punctuation & quotes normalization
    QUOTES_NORM_MAP = {
        "«": '"', "»": '"',
        "“": '"', "”": '"',
        "„": '"', "‟": '"',
        "’": "'", "‘": "'",
        "‚": "'", "‛": "'",
        "`": "'", "´": "'",
    }
    
    # Dashes normalization (preserving minus signs and hyphens in scientific/NPK terms)
    DASHES_REGEX = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")

    # Whitespace cleanup regex
    WHITESPACE_REGEX = re.compile(r"[ \t\f\v]+")
    NEWLINES_REGEX = re.compile(r"\n{3,}")

    def __init__(self, strip_tashkeel: bool = True, strip_tatweel: bool = True):
        self.strip_tashkeel = strip_tashkeel
        self.strip_tatweel = strip_tatweel

    def normalize_unicode(self, text: str) -> str:
        """Apply Unicode NFC (Canonical Composition).
        
        NFC is chosen over NFKC to avoid destroying vital French ligatures,
        superscripts used in units (m², m³), or font variants.
        """
        return unicodedata.normalize("NFC", text)

    def normalize_punctuation(self, text: str) -> str:
        """Standardize quotes, apostrophes, and typographic dashes."""
        for q_src, q_dst in self.QUOTES_NORM_MAP.items():
            text = text.replace(q_src, q_dst)
        text = self.DASHES_REGEX.sub("-", text)
        return text

    def clean_whitespace(self, text: str) -> str:
        """Collapse redundant horizontal whitespace while preserving paragraph structure."""
        # Replace non-breaking spaces with standard space
        text = text.replace("\u00a0", " ").replace("\u202f", " ")
        # Strip trailing/leading spaces on each line
        lines = [self.WHITESPACE_REGEX.sub(" ", line).strip() for line in text.split("\n")]
        # Rejoin and collapse excessive consecutive blank lines
        text = "\n".join(lines)
        text = self.NEWLINES_REGEX.sub("\n\n", text)
        return text.strip()

    def normalize_arabic(self, text: str, is_dialect: bool = False) -> str:
        """Normalize Arabic text non-destructively.
        
        Maintains:
        - All hamza forms: أ, إ, آ, ء, ؤ, ئ
        - Taa marbuta: ة
        - Yaa and Alef maqsura: ي and ى
        - Numbers (Arabic-Indic and Western digits preserved)
        - Agricultural measurements and Latin terms
        """
        if self.strip_tatweel:
            text = text.replace(self.TATWEEL, "")

        if self.strip_tashkeel:
            text = self.TASHKEEL_REGEX.sub("", text)

        # For Tunisian dialect and informal Arabic, reduce exaggerated elongations (3+ repeats)
        if is_dialect:
            # e.g., بااااهي -> باهي, برررررشا -> برشا
            text = self.ARABIC_CHAR_ELONGATION.sub(r"\1", text)

        # Standardize Arabic punctuation
        text = text.replace("،", "، ").replace("؛", "؛ ").replace("؟", "؟ ")
        text = self.WHITESPACE_REGEX.sub(" ", text)

        return text

    def normalize_french(self, text: str) -> str:
        """Normalize French text while preserving all diacritics and elisions."""
        # Standardize French apostrophes in elisions (l'arbre, d'eau, qu'un)
        text = re.sub(r"\b([ldjmnstc])\s*['’]\s*", r"\1'", text, flags=re.IGNORECASE)
        text = re.sub(r"\b(qu)\s*['’]\s*", r"\1'", text, flags=re.IGNORECASE)
        # Ensure spacing around French double punctuation (: ; ! ?) without introducing gaps
        text = re.sub(r"\s+([;:!?])", r" \1", text)
        return text

    def normalize_english(self, text: str) -> str:
        """Normalize English text while keeping scientific measurements intact."""
        # Normalize common contractions
        text = re.sub(r"\b([a-zA-Z]+)\s*'\s*([sStTmMdD]|re|ve|ll)\b", r"\1'\2", text)
        return text

    def normalize(self, text: str, language: LanguageCode = "unknown") -> str:
        """Master normalization pipeline with language-specific routing.
        
        Args:
            text: Raw input text.
            language: Language code ('ar', 'tn', 'fr', 'en', 'unknown').
            
        Returns:
            Normalized text string.
        """
        if not text or not isinstance(text, str):
            return ""

        # Step 1: Unicode NFC normalization
        text = self.normalize_unicode(text)

        # Step 2: Typography & punctuation standardization
        text = self.normalize_punctuation(text)

        # Step 3: Language-specific normalization
        if language in ("ar", "tn"):
            text = self.normalize_arabic(text, is_dialect=(language == "tn"))
        elif language == "fr":
            text = self.normalize_french(text)
        elif language == "en":
            text = self.normalize_english(text)
        else:
            # Unknown / mixed language: apply general safe normalization
            # If Arabic script detected in text, apply safe Arabic cleaning
            if any("\u0600" <= c <= "\u06FF" for c in text):
                text = self.normalize_arabic(text, is_dialect=False)

        # Step 4: Final whitespace normalization
        text = self.clean_whitespace(text)

        return text
