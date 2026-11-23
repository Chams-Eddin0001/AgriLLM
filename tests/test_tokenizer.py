"""
Tests for AgriLLM Multilingual BPE Tokenizer
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agrillm.tokenizer.bpe_tokenizer import AgriTokenizer, DEFAULT_SPECIAL_TOKENS


def test_tokenizer_load_and_special_tokens():
    """Verify saved tokenizer can be loaded and special tokens have expected IDs."""
    tok_dir = Path("data/tokenizer")
    assert (tok_dir / "tokenizer.json").exists(), "Tokenizer file missing, run scripts/train_tokenizer.py first"

    tokenizer = AgriTokenizer.load(tok_dir)
    assert tokenizer.vocab_size >= 256

    expected_ids = {
        "<pad>": 0,
        "<unk>": 1,
        "<bos>": 2,
        "<eos>": 3,
        "<ar>": 4,
        "<tn>": 5,
        "<fr>": 6,
        "<en>": 7,
        "<crop>": 8,
    }

    for token, exp_id in expected_ids.items():
        act_id = tokenizer.token_to_id(token)
        assert act_id == exp_id, f"Token {token} has ID {act_id}, expected {exp_id}"

    assert tokenizer.pad_token_id == 0
    assert tokenizer.unk_token_id == 1
    assert tokenizer.bos_token_id == 2
    assert tokenizer.eos_token_id == 3


def test_roundtrip_reconstruction_all_languages():
    """Verify 100% exact roundtrip decoding across all 4 languages."""
    tokenizer = AgriTokenizer.load("data/tokenizer")

    test_sentences = [
        # Arabic
        "شجرة الزيتون تقاوم الجفاف في الساحل والوسط.",
        # Tunisian Derja
        "الصابة متاع الزيتون السنة برشا باهية ولازم نداويو الدودة.",
        # French
        "L'olivier et le blé dur résistent à la sécheresse estivale.",
        # English
        "Durum wheat production requires split nitrogen applications.",
        # Scientific / Mixed
        "Traitement contre Phytophthora infestans avec 2.5 kg/ha de cuivre (NPK 15-15-15).",
    ]

    for sentence in test_sentences:
        token_ids = tokenizer.encode(sentence)
        decoded = tokenizer.decode(token_ids)
        assert decoded.strip() == sentence.strip(), f"Roundtrip failed:\nOriginal: {sentence}\nDecoded:  {decoded}"


def test_byte_fallback_zero_unk():
    """Verify byte fallback handles completely unseen characters and emojis with 0% <unk>."""
    tokenizer = AgriTokenizer.load("data/tokenizer")

    # Unseen characters: emoji tractor, Chinese character, rare symbol
    unseen_sentence = "فلاحة الزيتون في تونس 🚜 🌾"
    token_ids = tokenizer.encode(unseen_sentence)

    # Must NOT produce <unk> token ID
    unk_id = tokenizer.unk_token_id
    assert unk_id not in token_ids, f"<unk> token was emitted for unseen input: {token_ids}"

    # Must reconstruct exactly
    decoded = tokenizer.decode(token_ids)
    assert decoded.strip() == unseen_sentence.strip(), f"Byte fallback reconstruction mismatch:\nOrig: {unseen_sentence}\nDec:  {decoded}"


def test_conditioned_language_encoding():
    """Verify prepending <bos>, <lang>, and <eos> special tokens."""
    tokenizer = AgriTokenizer.load("data/tokenizer")

    text = "البرتقال المالطي في نابل"
    encoded = tokenizer.encode(text, add_special_tokens=True, lang="tn")

    assert encoded[0] == tokenizer.bos_token_id
    assert encoded[1] == tokenizer.token_to_id("<tn>")
    assert encoded[-1] == tokenizer.eos_token_id


def test_fertility_bounds():
    """Verify fertility (tokens per word) is within expected thresholds."""
    tokenizer = AgriTokenizer.load("data/tokenizer")

    samples = {
        "ar": "تعتبر شجرة الزيتون من أهم الأشجار المثمرة في تونس.",
        "tn": "الصابة متاع الزيتون السنة برشا باهية في جهة الساحل.",
        "fr": "L'irrigation de l'olivier permet d'obtenir un rendement optimal.",
        "en": "Olive trees are exceptionally well adapted to Mediterranean drought.",
    }

    for lang, s in samples.items():
        words = len(s.split())
        tokens = len(tokenizer.encode(s))
        fertility = tokens / words
        # Expect reasonable subword fertility
        assert fertility < 3.0, f"Fertility too high for {lang}: {fertility:.2f} tokens/word"


def run_all_tokenizer_tests():
    print("=" * 50)
    print("  AgriLLM Tokenizer Unit Tests")
    print("=" * 50)
    test_tokenizer_load_and_special_tokens()
    print("  ✓ Tokenizer loading and special token IDs verified")
    test_roundtrip_reconstruction_all_languages()
    print("  ✓ Exact roundtrip reconstruction passed across all 4 languages")
    test_byte_fallback_zero_unk()
    print("  ✓ Byte fallback verified (0% <unk> on unseen characters/emojis)")
    test_conditioned_language_encoding()
    print("  ✓ Conditioned language encoding (<bos> <lang> ... <eos>) passed")
    test_fertility_bounds()
    print("  ✓ Fertility bounds verified (< 3.0 tokens/word)")
    print("=" * 50)
    print("  ALL 5 TOKENIZER TESTS PASSED ✓")
    print("=" * 50)


if __name__ == "__main__":
    run_all_tokenizer_tests()
