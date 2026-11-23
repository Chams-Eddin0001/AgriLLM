"""
Tests for AgriLLM Multilingual Normalizer
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agrillm.data.normalizer import MultilingualNormalizer


def test_arabic_non_destructive():
    """Verify Arabic normalization strips tashkeel & tatweel without destroying hamza or taa marbuta."""
    norm = MultilingualNormalizer()

    # Tashkeel and tatweel removal
    raw = "تُـرْبَـةٌ زِرَاعِـيَّـةٌ غَنِـيَّـةٌ بِـالْمَـوَادِّ الْعُـضْـوِيَّـةِ"
    res = norm.normalize(raw, language="ar")
    assert res == "تربة زراعية غنية بالمواد العضوية", f"Unexpected result: {res}"

    # Hamza preservation: must NOT replace أ, إ, آ with ا
    raw_hamza = "إِنْتَاجُ الْأَسْمِدَةِ وَآفَاتُ الْمَحَاصِيلِ"
    res_hamza = norm.normalize(raw_hamza, language="ar")
    assert "إ" in res_hamza, "Hamza below (إ) was lost!"
    assert "أ" in res_hamza, "Hamza above (أ) was lost!"
    assert "آ" in res_hamza, "Madda (آ) was lost!"
    assert res_hamza == "إنتاج الأسمدة وآفات المحاصيل"

    # Taa marbuta preservation: ة must NOT become ه
    raw_tm = "شجرة الزيتون مقابل شبه الجزيرة"
    res_tm = norm.normalize(raw_tm, language="ar")
    assert res_tm.startswith("شجرة"), "Taa marbuta was altered!"
    assert "شبه" in res_tm, "Haa was altered!"


def test_tunisian_derja_preservation():
    """Verify Tunisian Derja vocabulary is preserved and not converted to MSA."""
    norm = MultilingualNormalizer()

    # Authentic Tunisian Derja agricultural sentence
    raw_tn = "الصابة متاع الزيتون السنة بااااهية بررررشا، لازم نداويو الدودة باش ما تهلكش الغلة."
    res_tn = norm.normalize(raw_tn, language="tn")

    # Dialectal markers must be intact
    assert "متاع" in res_tn, "Dialectal 'متاع' was lost!"
    assert "باش" in res_tn, "Dialectal 'باش' was lost!"
    assert "ما تهلكش" in res_tn, "Dialectal negation 'ما تهلكش' was lost!"
    assert "الغلة" in res_tn, "Dialectal 'الغلة' was lost!"
    assert "الصابة" in res_tn, "Dialectal 'الصابة' was lost!"

    # Elongations reduced
    assert "باهية" in res_tn, f"Elongation not reduced: {res_tn}"
    assert "برشا" in res_tn, f"Elongation not reduced: {res_tn}"


def test_french_accents_preservation():
    """Verify French accents and elisions are strictly preserved."""
    norm = MultilingualNormalizer()

    raw_fr = "« L'olivier et le blé dur résistent à la sécheresse grâce à une fertilisation azotée adaptée. »"
    res_fr = norm.normalize(raw_fr, language="fr")

    # Quotes normalized to ASCII quotes
    assert res_fr.startswith('"') and res_fr.endswith('"')
    # Accents intact
    for word in ["blé", "résistent", "sécheresse", "grâce", "azotée", "adaptée"]:
        assert word in res_fr, f"Accented French word '{word}' was modified or damaged: {res_fr}"
    # Elision intact
    assert "L'olivier" in res_fr


def test_scientific_measurements_preservation():
    """Verify scientific names, chemical formulas, and units are preserved."""
    norm = MultilingualNormalizer()

    raw = "Traitement contre Phytophthora infestans avec 2.5 kg/ha de cuivre à 25 °C et pH 6.5 (NPK 15-15-15)."
    res = norm.normalize(raw, language="fr")

    assert "Phytophthora infestans" in res
    assert "2.5 kg/ha" in res
    assert "25 °C" in res
    assert "pH 6.5" in res
    assert "NPK 15-15-15" in res


def test_multilingual_quotes_and_whitespace():
    """Verify typography and whitespace cleaning."""
    norm = MultilingualNormalizer()

    raw = "  First line with   extra   spaces.  \n\n\n\n\nSecond line with ‘curly quotes’ and em—dash.  "
    res = norm.normalize(raw, language="en")

    assert "  " not in res
    assert "\n\n\n" not in res
    assert "'curly quotes'" in res
    assert "em-dash" in res


def run_all_normalizer_tests():
    print("=" * 50)
    print("  AgriLLM Multilingual Normalizer Tests")
    print("=" * 50)
    test_arabic_non_destructive()
    print("  ✓ Arabic non-destructive normalization passed")
    test_tunisian_derja_preservation()
    print("  ✓ Tunisian Derja preservation passed")
    test_french_accents_preservation()
    print("  ✓ French accents preservation passed")
    test_scientific_measurements_preservation()
    print("  ✓ Scientific measurements preservation passed")
    test_multilingual_quotes_and_whitespace()
    print("  ✓ Typography and whitespace normalization passed")
    print("=" * 50)
    print("  ALL 5 NORMALIZER TESTS PASSED ✓")
    print("=" * 50)


if __name__ == "__main__":
    run_all_normalizer_tests()
