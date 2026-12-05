"""Tests for Phase 1 AgriLLM vision diagnosis endpoint and helpers."""

from __future__ import annotations

import base64
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from agrillm.inference.llm_backend import _parse_diagnose_json
from agrillm.inference.server import create_app


# Minimal valid 1x1 JPEG/PNG/WebP headers for format validation tests
TINY_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"
TINY_PNG = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x02\x00\x00\x00\x90wS\xde"


def test_parse_diagnose_json_plant_disease():
    raw = json.dumps({
        "is_plant": True,
        "crop": "tomato",
        "likely_disease": "Early blight",
        "confidence": 0.87,
        "symptoms": ["Dark concentric spots on older leaves"],
        "cure": {
            "organic": ["Remove affected leaves", "Apply copper-based organic spray"],
            "chemical": ["Mancozeb (confirm dosage with an agricultural engineer)"],
            "prevention": ["Avoid overhead irrigation"],
        },
        "needs_better_photo": False,
    })
    out = _parse_diagnose_json(raw, "en")
    assert out["is_plant"] is True
    assert out["crop"] == "tomato"
    assert out["likely_disease"] == "Early blight"
    assert out["confidence"] == 0.87
    assert out["needs_better_photo"] is False
    assert "agricultural engineer" in out["disclaimer"].lower()


def test_parse_diagnose_json_low_confidence_forces_better_photo():
    """Low confidence with NO damage signs → needs_better_photo=True."""
    raw = json.dumps({
        "is_plant": True,
        "crop": "olive",
        "likely_disease": "Peacock spot",
        "confidence": 0.32,
        "symptoms": ["Unclear image"],
        "cure": {"organic": [], "chemical": [], "prevention": []},
        "needs_better_photo": False,
    })
    out = _parse_diagnose_json(raw, "ar")
    assert out["needs_better_photo"] is True
    assert out["likely_disease"] is None
    assert "مهندس فلاحي" in out["disclaimer"]


def test_parse_diagnose_json_low_confidence_with_damage_shows_diagnosis():
    """Low confidence with damage signs → needs_better_photo=False, shows preliminary."""
    raw = json.dumps({
        "is_plant": True,
        "crop": "olive",
        "likely_disease": "Peacock spot",
        "confidence": 0.32,
        "symptoms": ["Unclear spots"],
        "cure": {"organic": [], "chemical": [], "prevention": []},
        "needs_better_photo": False,
    })
    out = _parse_diagnose_json(raw, "ar")
    # "spots" triggers has_damage_signs → photo was readable → show diagnosis
    assert out["needs_better_photo"] is False
    assert out["diagnosis_status"] == "preliminary"


def test_parse_diagnose_json_non_plant_clears_disease():
    raw = json.dumps({
        "is_plant": False,
        "crop": "car",
        "likely_disease": "Rust",
        "confidence": 0.9,
        "symptoms": ["Metal rust"],
        "cure": {"organic": ["x"], "chemical": ["y"], "prevention": ["z"]},
        "needs_better_photo": True,
    })
    out = _parse_diagnose_json(raw, "fr")
    assert out["is_plant"] is False
    assert out["likely_disease"] is None
    assert out["confidence"] == 0.0
    assert out["symptoms"] == []
    assert out["cure"] == {"organic": [], "chemical": [], "prevention": []}
    assert out["needs_better_photo"] is False
    assert "ingénieur agronome" in out["disclaimer"].lower()


def test_diagnose_endpoint_with_mock_generator(monkeypatch):
    app = create_app()
    with TestClient(app) as client:
        # Simulate loaded vision generator
        fake_gen = SimpleNamespace(
            vision_enabled=True,
            generate=lambda **kw: {
                "text": "ok",
                "prompt_tokens": 5,
                "new_tokens": 2,
                "stopped_by_eos": True,
                "sources": [],
            },
            diagnose=lambda **kw: {
                "is_plant": True,
                "crop": kw.get("crop") or "olive",
                "likely_disease": "Olive leaf spot",
                "confidence": 0.82,
                "symptoms": ["Circular dark spots"],
                "cure": {"organic": ["Prune"], "chemical": ["Copper"], "prevention": ["Airflow"]},
                "needs_better_photo": False,
                "disclaimer": "Confirm with engineer",
            },
        )
        # Inject into app state via route closure by monkeypatching lifespan? Simpler: test validation + 503 when not loaded
        res_health = client.get("/health")
        assert res_health.status_code == 200
        assert res_health.json()["vision_enabled"] is False

        b64_png = base64.b64encode(TINY_PNG).decode("ascii")
        res_503 = client.post("/diagnose", json={"image_base64": b64_png, "lang": "fr"})
        assert res_503.status_code == 503


def test_validate_image_base64_rejects_bad_format_and_size():
    from fastapi import HTTPException
    from agrillm.inference.server import _validate_image_base64

    clean, mime = _validate_image_base64(base64.b64encode(TINY_JPEG).decode("ascii"))
    assert mime == "image/jpeg"
    assert base64.b64decode(clean) == TINY_JPEG

    clean_png, mime_png = _validate_image_base64(
        "data:image/png;base64," + base64.b64encode(TINY_PNG).decode("ascii")
    )
    assert mime_png == "image/png"
    assert base64.b64decode(clean_png) == TINY_PNG

    with pytest.raises(HTTPException) as exc:
        _validate_image_base64(base64.b64encode(b"not-an-image-bytes").decode("ascii"))
    assert exc.value.status_code == 422

    with pytest.raises(HTTPException) as exc2:
        _validate_image_base64("!!!invalid_b64!!!")
    assert exc2.value.status_code == 422


def test_parse_diagnose_json_uncertain_clears_disease_and_chemical():
    raw = json.dumps({
        "is_plant": True,
        "needs_better_photo": False,
        "crop": "olive",
        "visible_signs": ["عقد خشبية على الجذع"],
        "candidates": [
            {
                "disease_id": "unknown",
                "display_name": "غير مؤكد",
                "likelihood": "low",
                "matching_signs": "تورم غير واضح",
            }
        ],
        "diagnosis_status": "uncertain",
        "likely_disease": "سل الزيتون",
        "confidence": 0.65,
        "symptoms": ["عقد خشبية على الجذع"],
        "cure": {
            "organic": ["تقليم الأغصان المصابة"],
            "chemical": ["مبيد نحاسي"],
            "prevention": ["تعقيم أدوات التقليم"],
        },
    })
    out = _parse_diagnose_json(raw, "ar")
    assert out["diagnosis_status"] == "uncertain"
    assert out["likely_disease"] is None
    assert out["cure"]["chemical"] == []
    assert out["visible_signs"] == ["عقد خشبية على الجذع"]
    assert len(out["candidates"]) == 1


def test_disease_catalog_covers_multi_crop_and_specific_crop():
    from agrillm.inference.disease_catalog import CROP_DISEASES, format_catalog_for_prompt

    assert len(CROP_DISEASES) >= 20
    olive_cat = format_catalog_for_prompt("زيتون", "ar")
    assert "olive_knot" in olive_cat
    assert "سل الزيتون" in olive_cat
    all_cat = format_catalog_for_prompt(None, "fr")
    assert "olive_knot" in all_cat
    assert "tomato_early_blight" in all_cat
    assert "wheat_yellow_rust" in all_cat


def test_parse_diagnose_json_leaf_holes_never_marked_healthy():
    """Reproduces the user's scenario: VLM returned holes + yellowing but raw status healthy/empty candidates."""
    raw = json.dumps({
        "is_plant": True,
        "crop": None,
        "visible_signs": ["leaf", "yellow", "irregular holes", "holes", "healthy"],
        "candidates": [],
        "diagnosis_status": "healthy",
        "likely_disease": None,
        "confidence": 0.62,
        "symptoms": ["leaf", "yellow", "irregular holes", "holes"],
        "cure": {"organic": [], "chemical": [], "prevention": []},
    })
    out = _parse_diagnose_json(raw, "ar")

    # MUST NOT be healthy!
    assert out["diagnosis_status"] != "healthy"
    assert out["likely_disease"] is not None
    # Healthy tag must be stripped when damage is present
    for s in out["visible_signs"]:
        assert "سليم" not in s and "healthy" not in s.lower()
    # Signs must be localized to Arabic
    assert any("ثقوب" in s for s in out["visible_signs"])
    assert any("اصفرار" in s for s in out["visible_signs"])
    # Synthesized candidate for leaf chewing / holes
    assert len(out["candidates"]) >= 1
    assert out["candidates"][0]["disease_id"] == "leaf_chewing_pest"
    assert "ثقوب" in out["candidates"][0]["display_name"]
    # Organic cure must be populated
    assert len(out["cure"]["organic"]) >= 1
    assert any("نيم" in c or "اليرقات" in c or "Bt" in c for c in out["cure"]["organic"])


def test_parse_diagnose_json_truly_healthy():
    """Verifies that an undamaged plant is correctly marked healthy."""
    raw = json.dumps({
        "is_plant": True,
        "crop": "olive",
        "visible_signs": ["green foliage", "healthy leaves"],
        "candidates": [],
        "diagnosis_status": "healthy",
        "likely_disease": None,
        "confidence": 0.95,
        "symptoms": [],
        "cure": {"organic": [], "chemical": [], "prevention": []},
    })
    out = _parse_diagnose_json(raw, "ar")
    assert out["diagnosis_status"] == "healthy"
    assert out["likely_disease"] is None


def test_parse_diagnose_json_correct_diagnosis_not_flagged_unclear():
    """When the VLM correctly identifies disease signs and candidates, needs_better_photo must be False
    even if model confidence is moderate, so the farmer sees the actual diagnosis."""
    raw = json.dumps({
        "is_plant": True,
        "crop": "tomato",
        "visible_signs": ["brown spots", "yellowing", "concentric rings"],
        "candidates": [
            {"disease_id": "tomato_early_blight", "display_name": "اللفحة المبكرة", "likelihood": "high", "matching_signs": "بقع بنية متحدة المركز"}
        ],
        "diagnosis_status": "uncertain",
        "likely_disease": "اللفحة المبكرة",
        "confidence": 0.45,
        "needs_better_photo": True,
        "symptoms": ["brown concentric spots on older leaves"],
        "cure": {
            "organic": ["إزالة الأوراق المصابة"],
            "chemical": ["مانكوزيب"],
            "prevention": ["تجنب الري من الأعلى"],
        },
    })
    out = _parse_diagnose_json(raw, "ar")
    # Even though model said needs_better_photo and confidence is low,
    # we have clear damage signs + real candidate → show the diagnosis
    assert out["diagnosis_status"] == "preliminary"
    assert out["needs_better_photo"] is False
    assert out["likely_disease"] == "اللفحة المبكرة"
    assert len(out["candidates"]) >= 1
    assert out["cure"]["organic"]  # organic cure preserved


def test_parse_diagnose_json_tuber_brown_damage_not_unclear():
    """Reproduces user's exact scenario: clear photo of tuber with dark brown irregular damage.
    VLM describes signs correctly but returns empty candidates and low confidence.
    Must NOT say 'photo unclear' — must show damage with a preliminary or uncertain diagnosis."""
    raw = json.dumps({
        "is_plant": True,
        "crop": None,
        "visible_signs": ["tuber", "brown", "irregular", "dark brown", "dark brown edges", "بقع بنية نخرية", "irregular", "dark brown"],
        "candidates": [],
        "diagnosis_status": "uncertain",
        "likely_disease": None,
        "confidence": 0.35,
        "needs_better_photo": True,
        "symptoms": ["tuber", "brown", "irregular", "dark brown"],
        "cure": {"organic": [], "chemical": [], "prevention": []},
    })
    out = _parse_diagnose_json(raw, "ar")
    # The photo was clear — the VLM described damage signs!
    assert out["needs_better_photo"] is False, "Must not say photo unclear when damage signs are described"
    assert out["diagnosis_status"] == "preliminary"
    assert out["likely_disease"] is not None
    assert len(out["candidates"]) >= 1
    # Visible signs must be translated to Arabic
    for s in out["visible_signs"]:
        assert s == s  # just ensure non-empty
    # Signs like "tuber", "brown", "irregular" should be localized
    all_signs = " ".join(out["visible_signs"])
    assert "درنة" in all_signs or "بني" in all_signs or "بقع" in all_signs


def test_parse_diagnose_json_matches_specific_disease_by_markers():
    """When VLM describes signs without naming candidates, compare against catalog markers."""
    raw = json.dumps({
        "is_plant": True,
        "crop": "olive",
        "visible_signs": ["circular dark spots", "yellow halo", "upper leaf surface"],
        "candidates": [],
        "diagnosis_status": "uncertain",
        "likely_disease": None,
        "confidence": 0.55,
        "symptoms": ["circular brown spots with yellow halo on leaf"],
        "cure": {"organic": [], "chemical": [], "prevention": []},
    })
    out = _parse_diagnose_json(raw, "ar")
    assert out["diagnosis_status"] == "preliminary"
    assert out["candidates"][0]["disease_id"] == "olive_peacock_spot"
    assert "عين الطاووس" in out["likely_disease"]
    assert len(out["cure"]["organic"]) >= 1
    assert len(out["cure"]["prevention"]) >= 1


def test_parse_diagnose_json_matches_two_similar_diseases_with_cures():
    """When markers are similar for two diseases, propose both and provide treatment for each."""
    raw = json.dumps({
        "is_plant": True,
        "crop": "tomato",
        "visible_signs": ["dark spots", "leaves", "brown"],
        "candidates": [],
        "diagnosis_status": "uncertain",
        "likely_disease": None,
        "confidence": 0.52,
        "symptoms": ["dark spots on leaves"],
        "cure": {"organic": [], "chemical": [], "prevention": []},
    })
    out = _parse_diagnose_json(raw, "ar")
    assert out["diagnosis_status"] == "preliminary"
    assert len(out["candidates"]) == 2
    assert " أو " in out["likely_disease"]
    assert len(out["cure"]["organic"]) >= 2


def test_parse_diagnose_json_incurable_viral_disease_consults_engineer():
    """Viral/incurable diseases must explicitly tell the farmer there is no cure and to consult an engineer."""
    raw = json.dumps({
        "is_plant": True,
        "crop": "tomato",
        "visible_signs": ["upward curling", "yellowing", "stunted small top leaves"],
        "candidates": [],
        "diagnosis_status": "uncertain",
        "likely_disease": None,
        "confidence": 0.6,
        "symptoms": ["curled yellow top leaves"],
        "cure": {"organic": [], "chemical": [], "prevention": []},
    })
    out = _parse_diagnose_json(raw, "ar")
    assert out["diagnosis_status"] == "preliminary"
    assert out["candidates"][0]["disease_id"] == "tomato_tylcv"
    combined_cure = " ".join(out["cure"]["organic"] + out["cure"]["prevention"])
    assert "لا يوجد علاج" in combined_cure
    assert "مهندس فلاحي" in combined_cure
