"""
AgriLLM Multilingual BPE Tokenizer

Implements a Byte-Pair Encoding (BPE) tokenizer trained from scratch
for Arabic, Tunisian Arabic (Derja), French, and English agricultural text.

Features:
- Byte-level BPE (GPT/LLaMA style): guaranteed 0% unknown token (<unk>) rate.
- Domain and multilingual special tokens:
    <pad>   : Padding (ID: 0)
    <unk>   : Unknown fallback (ID: 1)
    <bos>   : Beginning of sequence (ID: 2)
    <eos>   : End of sequence (ID: 3)
    <ar>    : Modern Standard Arabic indicator (ID: 4)
    <tn>    : Tunisian Derja indicator (ID: 5)
    <fr>    : French indicator (ID: 6)
    <en>    : English indicator (ID: 7)
    <crop>  : Agricultural entity indicator (ID: 8)
- Exact round-trip string reconstruction across all scripts.
- Fertility benchmarking and vocabulary utilization evaluation.
- Trained entirely from scratch without pretrained weights or external APIs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Optional, Any

from tokenizers import Tokenizer, models, pre_tokenizers, trainers, decoders, processors

DEFAULT_SPECIAL_TOKENS = [
    "<pad>",
    "<unk>",
    "<bos>",
    "<eos>",
    "<ar>",
    "<tn>",
    "<fr>",
    "<en>",
    "<crop>",
]


class AgriTokenizer:
    """Multilingual agricultural BPE tokenizer."""

    def __init__(
        self,
        tokenizer: Optional[Tokenizer] = None,
        vocab_size: int = 8000,
        special_tokens: Optional[list[str]] = None,
    ):
        self.vocab_size = vocab_size
        self.special_tokens = special_tokens or DEFAULT_SPECIAL_TOKENS.copy()
        
        if tokenizer is not None:
            self._tokenizer = tokenizer
        else:
            self._tokenizer = self._build_fresh_tokenizer()

    def _build_fresh_tokenizer(self) -> Tokenizer:
        """Construct a fresh byte-level BPE tokenizer instance."""
        bpe_model = models.BPE(unk_token="<unk>")
        tok = Tokenizer(bpe_model)
        
        # ByteLevel pre-tokenizer enables lossless tokenization of all UTF-8 bytes
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        # ByteLevel decoder reverses byte tokenization to original UTF-8 characters
        tok.decoder = decoders.ByteLevel()
        
        return tok

    def train_from_iterator(
        self,
        iterator: Iterable[str],
        vocab_size: Optional[int] = None,
        min_frequency: int = 2,
    ) -> None:
        """Train tokenizer from a Python string iterator.
        
        Args:
            iterator: Iterable of text documents.
            vocab_size: Vocabulary size target (defaults to self.vocab_size).
            min_frequency: Minimum subword frequency required to merge.
        """
        target_vocab = vocab_size or self.vocab_size
        
        trainer = trainers.BpeTrainer(
            vocab_size=target_vocab,
            min_frequency=min_frequency,
            special_tokens=self.special_tokens,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        
        self._tokenizer.train_from_iterator(iterator, trainer=trainer)
        self.vocab_size = self._tokenizer.get_vocab_size()

    def train_from_files(
        self,
        files: list[str | Path],
        vocab_size: Optional[int] = None,
        min_frequency: int = 2,
    ) -> None:
        """Train tokenizer directly from text files on disk."""
        target_vocab = vocab_size or self.vocab_size
        str_files = [str(f) for f in files]
        
        trainer = trainers.BpeTrainer(
            vocab_size=target_vocab,
            min_frequency=min_frequency,
            special_tokens=self.special_tokens,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        
        self._tokenizer.train(str_files, trainer=trainer)
        self.vocab_size = self._tokenizer.get_vocab_size()

    def encode(
        self,
        text: str,
        add_special_tokens: bool = False,
        lang: Optional[str] = None,
    ) -> list[int]:
        """Encode text into a list of token integer IDs.
        
        Args:
            text: Input string.
            add_special_tokens: If True, wraps sequence with <bos> and <eos>.
            lang: Optional language tag ('ar', 'tn', 'fr', 'en') prepended after <bos>.
            
        Returns:
            List of integer token IDs.
        """
        encoding = self._tokenizer.encode(text)
        token_ids = encoding.ids

        if add_special_tokens or lang is not None:
            prefix: list[int] = []
            suffix: list[int] = []
            
            if add_special_tokens:
                bos_id = self.token_to_id("<bos>")
                if bos_id is not None:
                    prefix.append(bos_id)

            if lang:
                lang_tag = f"<{lang.lower()}>"
                lang_id = self.token_to_id(lang_tag)
                if lang_id is not None:
                    prefix.append(lang_id)

            if add_special_tokens:
                eos_id = self.token_to_id("<eos>")
                if eos_id is not None:
                    suffix.append(eos_id)

            return prefix + token_ids + suffix

        return token_ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        """Decode integer token IDs back to a reconstructed string."""
        return self._tokenizer.decode(token_ids, skip_special_tokens=skip_special_tokens)

    def get_vocab_size(self) -> int:
        """Actual number of tokens in the trained vocabulary."""
        return self._tokenizer.get_vocab_size()

    def token_to_id(self, token: str) -> Optional[int]:
        """Get integer ID for a token string."""
        return self._tokenizer.token_to_id(token)

    def id_to_token(self, token_id: int) -> Optional[str]:
        """Get token string for an integer ID."""
        return self._tokenizer.id_to_token(token_id)

    @property
    def pad_token_id(self) -> int:
        idx = self.token_to_id("<pad>")
        return idx if idx is not None else 0

    @property
    def unk_token_id(self) -> int:
        idx = self.token_to_id("<unk>")
        return idx if idx is not None else 1

    @property
    def bos_token_id(self) -> int:
        idx = self.token_to_id("<bos>")
        return idx if idx is not None else 2

    @property
    def eos_token_id(self) -> int:
        idx = self.token_to_id("<eos>")
        return idx if idx is not None else 3

    def save(self, directory: str | Path) -> None:
        """Save tokenizer configuration and vocabulary files."""
        dir_path = Path(directory)
        dir_path.mkdir(parents=True, exist_ok=True)
        
        model_file = dir_path / "tokenizer.json"
        self._tokenizer.save(str(model_file))
        
        meta_file = dir_path / "tokenizer_config.json"
        with open(meta_file, "w", encoding="utf-8") as f:
            json.dump({
                "vocab_size": self.vocab_size,
                "actual_vocab_size": self._tokenizer.get_vocab_size(),
                "special_tokens": self.special_tokens,
                "model_type": "byte_level_bpe",
            }, f, indent=2)

    @classmethod
    def load(cls, directory: str | Path) -> "AgriTokenizer":
        """Load tokenizer from saved directory."""
        dir_path = Path(directory)
        model_file = dir_path / "tokenizer.json"
        meta_file = dir_path / "tokenizer_config.json"
        
        if not model_file.exists():
            raise FileNotFoundError(f"Missing tokenizer file: {model_file}")

        tok = Tokenizer.from_file(str(model_file))
        
        special_tokens = DEFAULT_SPECIAL_TOKENS
        vocab_size = tok.get_vocab_size()
        if meta_file.exists():
            with open(meta_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                special_tokens = data.get("special_tokens", DEFAULT_SPECIAL_TOKENS)
                vocab_size = data.get("vocab_size", vocab_size)

        instance = cls(tokenizer=tok, vocab_size=vocab_size, special_tokens=special_tokens)
        return instance

    def evaluate(self, test_samples: dict[str, list[str]]) -> dict[str, Any]:
        """Comprehensive evaluation across test sentences.
        
        Args:
            test_samples: Mapping from language code ('ar', 'tn', 'fr', 'en')
                          to a list of representative sentences.
                          
        Returns:
            Dictionary with fertility metrics, roundtrip accuracy, and byte fallback stats.
        """
        results: dict[str, Any] = {
            "per_language": {},
            "overall": {
                "total_samples": 0,
                "total_words": 0,
                "total_chars": 0,
                "total_tokens": 0,
                "roundtrip_perfect_matches": 0,
                "roundtrip_accuracy_pct": 100.0,
                "unk_tokens_observed": 0,
                "tokens_per_word_fertility": 0.0,
                "tokens_per_character": 0.0,
            },
            "special_tokens_verified": True,
            "vocabulary_size": self._tokenizer.get_vocab_size(),
        }

        # Check special tokens recognition
        for st in self.special_tokens:
            tid = self.token_to_id(st)
            if tid is None:
                results["special_tokens_verified"] = False

        total_words_all = 0
        total_chars_all = 0
        total_tokens_all = 0
        perfect_roundtrips_all = 0
        total_samples_all = 0
        unk_count = 0

        unk_id = self.unk_token_id

        for lang, sentences in test_samples.items():
            lang_words = 0
            lang_chars = 0
            lang_tokens = 0
            perfect_rt = 0

            for s in sentences:
                words = len(s.split())
                chars = len(s)
                encoded_ids = self.encode(s)
                decoded_str = self.decode(encoded_ids)

                lang_words += words
                lang_chars += chars
                lang_tokens += len(encoded_ids)
                
                # Check UNK
                unk_count += encoded_ids.count(unk_id)

                # Roundtrip check
                if decoded_str.strip() == s.strip():
                    perfect_rt += 1

            n = len(sentences)
            total_samples_all += n
            total_words_all += lang_words
            total_chars_all += lang_chars
            total_tokens_all += lang_tokens
            perfect_roundtrips_all += perfect_rt

            fertility = lang_tokens / (lang_words or 1)
            tokens_per_char = lang_tokens / (lang_chars or 1)
            rt_pct = (perfect_rt / (n or 1)) * 100.0

            results["per_language"][lang] = {
                "num_samples": n,
                "word_count": lang_words,
                "character_count": lang_chars,
                "token_count": lang_tokens,
                "tokens_per_word_fertility": round(fertility, 3),
                "tokens_per_character": round(tokens_per_char, 3),
                "roundtrip_accuracy_pct": round(rt_pct, 2),
            }

        results["overall"]["total_samples"] = total_samples_all
        results["overall"]["total_words"] = total_words_all
        results["overall"]["total_chars"] = total_chars_all
        results["overall"]["total_tokens"] = total_tokens_all
        results["overall"]["roundtrip_perfect_matches"] = perfect_roundtrips_all
        results["overall"]["roundtrip_accuracy_pct"] = round(
            (perfect_roundtrips_all / (total_samples_all or 1)) * 100.0, 2
        )
        results["overall"]["unk_tokens_observed"] = unk_count
        results["overall"]["tokens_per_word_fertility"] = round(
            total_tokens_all / (total_words_all or 1), 3
        )
        results["overall"]["tokens_per_character"] = round(
            total_tokens_all / (total_chars_all or 1), 3
        )

        return results
