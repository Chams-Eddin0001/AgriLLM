"""
Tests for AgriLLM Corpus Pipeline and Deduplication
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from agrillm.data.corpus import CorpusPipeline, LanguageIdentifier


def test_license_enforcement():
    """Verify that records with invalid or missing licenses are strictly rejected."""
    pipe = CorpusPipeline()

    # Allowed license: CC-BY-4.0
    valid_rec = {
        "doc_id": "TEST-01",
        "title": "Olive Pruning",
        "source_url": "https://example.org/olive",
        "license": "CC-BY-4.0",
        "text": "L'olivier nécessite une taille d'entretien régulière chaque année après la récolte des olives.",
        "language": "fr",
        "crops": ["olive"]
    }
    ok, reason = pipe.ingest_record(valid_rec)
    assert ok, f"Valid record rejected: {reason}"

    # Disallowed license: All Rights Reserved / Proprietary
    invalid_lic_rec = {
        "doc_id": "TEST-02",
        "title": "Secret Tomato Guide",
        "source_url": "https://example.org/tomato",
        "license": "All Rights Reserved - Copyright 2024",
        "text": "Tomato diseases include early blight and late blight caused by fungi.",
        "language": "en"
    }
    ok_inv, reason_inv = pipe.ingest_record(invalid_lic_rec)
    assert not ok_inv, "Disallowed license was accepted!"
    assert reason_inv == "incompatible_or_unknown_license"

    # Missing license
    no_lic_rec = {
        "doc_id": "TEST-03",
        "title": "Wheat Guide",
        "source_url": "https://example.org/wheat",
        "license": "",
        "text": "Wheat rust is caused by Puccinia striiformis on cereal crops.",
        "language": "en"
    }
    ok_no, reason_no = pipe.ingest_record(no_lic_rec)
    assert not ok_no, "Missing license was accepted!"


def test_exact_deduplication():
    """Verify that exact duplicate documents are detected and rejected by SHA-256."""
    pipe = CorpusPipeline()

    doc_text = "زراعة الطماطم في تونس تتطلب رياً منتظماً ومراقبة دقيقة لمرض اللفحة المتأخرة."
    rec1 = {
        "doc_id": "DOC-A",
        "title": "Tomato 1",
        "source_url": "https://example.org/1",
        "license": "CC-BY-3.0 IGO",
        "text": doc_text,
        "language": "ar",
        "crops": ["tomato"]
    }
    rec2 = {
        "doc_id": "DOC-B",
        "title": "Tomato 2 (Duplicate)",
        "source_url": "https://example.org/2",
        "license": "CC-BY-3.0 IGO",
        "text": doc_text,  # Identical text
        "language": "ar",
        "crops": ["tomato"]
    }

    ok1, _ = pipe.ingest_record(rec1)
    ok2, reason2 = pipe.ingest_record(rec2)

    assert ok1, "First occurrence rejected!"
    assert not ok2, "Exact duplicate was accepted!"
    assert reason2 == "exact_duplicate"
    assert pipe.exact_duplicate_count == 1


def test_near_duplicate_detection():
    """Verify that near-identical documents exceeding threshold are flagged."""
    pipe = CorpusPipeline(near_dedup_threshold=0.85)

    base_text = "L'irrigation déficitaire de l'olivier en Tunisie permet d'économiser l'eau tout en maintenant un rendement optimal d'huile d'olive de qualité."
    variant_text = "L'irrigation déficitaire de l'olivier en Tunisie permet d'économiser l'eau tout en maintenant un rendement optimal d'huile d'olive de très bonne qualité."

    rec1 = {
        "doc_id": "NEAR-1",
        "title": "Olive Water 1",
        "source_url": "https://example.org/ol1",
        "license": "CC-BY-4.0",
        "text": base_text,
        "language": "fr",
        "crops": ["olive"]
    }
    rec2 = {
        "doc_id": "NEAR-2",
        "title": "Olive Water 2 (Near Duplicate)",
        "source_url": "https://example.org/ol2",
        "license": "CC-BY-4.0",
        "text": variant_text,
        "language": "fr",
        "crops": ["olive"]
    }

    ok1, _ = pipe.ingest_record(rec1)
    ok2, reason2 = pipe.ingest_record(rec2)

    assert ok1
    assert not ok2, "Near duplicate was accepted!"
    assert reason2 == "near_duplicate"
    assert pipe.near_duplicate_count == 1


def test_language_detection_and_uncertainty():
    """Verify language detection and flagging of uncertain cases."""
    # French
    lang_fr, uncert_fr = LanguageIdentifier.detect("Le blé dur est la principale céréale cultivée dans les plaines de la Tunisie septentrionale.")
    assert lang_fr == "fr" and not uncert_fr

    # Arabic
    lang_ar, uncert_ar = LanguageIdentifier.detect("تعتبر شجرة الزيتون رمز الفلاحة التونسية وتغطي مساحات شاسعة في الساحل والوسط.")
    assert lang_ar == "ar" and not uncert_ar

    # Tunisian Derja
    lang_tn, uncert_tn = LanguageIdentifier.detect("الصابة متاع الزيتون السنة برشا باهية، لازم نداويو الدودة باش ما تهلكش الغلة.")
    assert lang_tn == "tn" and not uncert_tn

    # English
    lang_en, uncert_en = LanguageIdentifier.detect("Citrus trees require well-drained soils and balanced nitrogen fertilization to avoid leaf chlorosis.")
    assert lang_en == "en" and not uncert_en

    # Ambiguous / too short -> uncertain
    lang_unk, uncert_unk = LanguageIdentifier.detect("123 456 ?")
    assert lang_unk == "uncertain" and uncert_unk


def test_split_leakage_prevention():
    """Verify zero overlap between train, validation, and test splits."""
    pipe = CorpusPipeline(near_dedup_threshold=1.0)  # Focus test on splitting logic

    topics = [
        "L'olivier et la taille des branches en hiver pour favoriser la fructification printanière.",
        "La fertilisation du blé dur en azote fractionné selon les stades phénologiques.",
        "Le mildiou de la pomme de terre causé par Phytophthora infestans en zone humide.",
        "La lutte intégrée contre la mouche des fruits Ceratitis capitata dans les vergers d'agrumes.",
        "L'irrigation goutte-à-goutte de la tomate sous serre dans le Sahel tunisien.",
        "Les sols calcaires et la carence en fer chez les jeunes plants d'agrumes greffés.",
        "Le désherbage raisonné des céréales d'hiver dans les plaines de la Medjerda.",
        "La récolte manuelle des olives destinées à la production d'huile extra-vierge.",
        "La surveillance épidémiologique de Xylella fastidiosa aux frontières phytosanitaires.",
        "La résistance des variétés locales de blé dur à la rouille jaune et à la septoriose.",
        "L'apport de matière organique par compostage des sous-produits de l'huilerie et grignons.",
        "Les besoins en froid hivernal des variétés d'arbres fruitiers sous climat méditerranéen.",
        "Le contrôle biologique des pucerons par lâchers d'auxiliaires dans les cultures maraîchères.",
        "L'analyse physico-chimique de l'eau d'irrigation pour prévenir la salinisation des terres.",
        "Le stockage des céréales en silos aérés pour éviter l'infestation par le charançon du blé.",
        "Les techniques de greffage en fente pour la multiplication végétative de l'olivier.",
        "Le cycle biologique de la teigne de la pomme de terre en conditions de conservation artisanale.",
        "La gestion du stress hydrique estival dans les plantations d'oliviers du centre et du sud.",
        "L'utilisation de pièges à phéromones pour le suivi des populations de la mineuse de la tomate.",
        "Le rôle des brise-vents dans la protection des agrumeraies contre les vents desséchants du sirocco."
    ]

    for i, topic in enumerate(topics):
        pipe.ingest_record({
            "doc_id": f"SPLIT-{i:02d}",
            "title": f"Agronomie Document {i}",
            "source_url": f"https://example.org/agri/{i}",
            "license": "CC-BY-4.0",
            "text": f"Document de référence agronomique numéro {i} : {topic} Cette pratique assure la durabilité des rendements.",
            "language": "fr",
            "crops": ["olive", "wheat", "potato", "citrus", "tomato"][i % 5]
        })

    splits = pipe.split_dataset(train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42)

    train_ids = {d.doc_id for d in splits["train"]}
    val_ids = {d.doc_id for d in splits["val"]}
    test_ids = {d.doc_id for d in splits["test"]}

    assert len(train_ids) > 0
    assert len(val_ids) > 0
    assert len(test_ids) > 0
    assert len(train_ids.intersection(val_ids)) == 0
    assert len(train_ids.intersection(test_ids)) == 0
    assert len(val_ids.intersection(test_ids)) == 0
    assert len(train_ids) + len(val_ids) + len(test_ids) == len(pipe.documents)


def run_all_corpus_tests():
    print("=" * 50)
    print("  AgriLLM Corpus Pipeline Tests")
    print("=" * 50)
    test_license_enforcement()
    print("  ✓ License enforcement passed")
    test_exact_deduplication()
    print("  ✓ Exact SHA-256 deduplication passed")
    test_near_duplicate_detection()
    print("  ✓ Near-duplicate detection passed")
    test_language_detection_and_uncertainty()
    print("  ✓ Language detection & uncertainty handling passed")
    test_split_leakage_prevention()
    print("  ✓ Zero-leakage train/val/test splitting passed")
    print("=" * 50)
    print("  ALL 5 CORPUS TESTS PASSED ✓")
    print("=" * 50)


if __name__ == "__main__":
    run_all_corpus_tests()
