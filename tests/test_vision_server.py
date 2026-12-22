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


def test_parse_diagnose_json_low_confidence_with_damage_stays_uncertain():
    """Low confidence with damage signs -> status stays uncertain (keyword heuristic cannot set preliminary)."""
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
    assert out["diagnosis_status"] == "uncertain"
    assert out["likely_disease"] is None
    assert out["needs_better_photo"] is True
    assert out["engine"] == "vlm"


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


def test_diagnose_endpoint_with_mock_generator(monkeypatch, tmp_path):
    import io
    import torch
    import torch.nn as nn
    from PIL import Image
    from agrillm.inference.llm_backend import _run_classifier_diagnose
    from agrillm.inference.vision_classifier import VisionClassifier

    # Build a deterministic tiny classifier fixture
    class BiasNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(3, 4)

        def forward(self, x):
            return self.fc(self.pool(x).flatten(1))

    net = BiasNet()
    with torch.no_grad():
        net.fc.weight.zero_()
        net.fc.bias.copy_(torch.tensor([6.0, 0.0, 0.0, 0.0]))  # Strongly predicts olive_knot
    pt_path = tmp_path / "tiny.pt"
    torch.jit.trace(net, torch.randn(1, 3, 224, 224)).save(str(pt_path))
    clf = VisionClassifier(
        pt_path,
        {
            "classes": ["olive_knot", "olive_peacock_spot", "olive_healthy", "unknown"],
            "crop_map": {"olive_knot": "olive", "olive_peacock_spot": "olive", "olive_healthy": "olive", "unknown": "unknown"},
            "temperature": 1.0,
        },
    )

    monkeypatch.setenv("AGRILLM_DB_PATH", str(tmp_path / "diag.sqlite3"))
    monkeypatch.setenv("AGRILLM_USER_DATA_DIR", str(tmp_path / "users"))
    app = create_app()
    with TestClient(app) as client:
        res_health = client.get("/health")
        assert res_health.status_code == 200
        assert res_health.json()["vision_enabled"] is False

        b64_png = base64.b64encode(TINY_PNG).decode("ascii")
        res_503 = client.post("/diagnose", json={"image_base64": b64_png, "lang": "fr"})
        assert res_503.status_code == 503

        # Wire real VisionClassifier fixture into app.state.gen
        app.state.gen = SimpleNamespace(
            vision_enabled=True,
            diagnose=lambda image_base64, mime_type="image/jpeg", crop=None, lang="ar": _run_classifier_diagnose(
                clf, None, image_base64=image_base64, crop=crop, lang_eff=(lang or "en")
            ),
        )
        buf = io.BytesIO()
        Image.new("RGB", (64, 48), (40, 120, 40)).save(buf, format="JPEG")
        jpg_bytes = buf.getvalue()
        b64_jpg = base64.b64encode(jpg_bytes).decode("ascii")

        # Supported crop -> /diagnose returns engine="classifier" and top_probabilities
        res_ok = client.post("/diagnose", json={"image_base64": b64_jpg, "crop": "olive", "lang": "en"})
        assert res_ok.status_code == 200
        body = res_ok.json()
        assert body["engine"] == "classifier"
        assert body["diagnosis_status"] == "preliminary"
        assert len(body["top_probabilities"]) == 3
        assert body["top_probabilities"][0]["class_id"] == "olive_knot"

        # Unsupported crop -> /api/uploads/photo returns explicit unsupported crop note
        res_up = client.post(
            "/api/uploads/photo",
            files={"file": ("barley.jpg", jpg_bytes, "image/jpeg")},
            data={"crop": "barley", "lang": "en"},
        )
        assert res_up.status_code == 200
        diag = res_up.json()["diagnosis"]
        assert diag["engine"] == "classifier"
        assert diag["diagnosis_status"] == "uncertain"
        assert "crop not supported by the photo classifier" in (diag.get("note") or "")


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
    """Reproduces the user's scenario: VLM returned holes + yellowing but raw status healthy/empty candidates.
    Safety guard downgrades healthy -> uncertain and adds only a 'possible' (low-likelihood) suggestion."""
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

    # MUST NOT be healthy and MUST NOT promote to preliminary via heuristic!
    assert out["diagnosis_status"] == "uncertain"
    assert out["likely_disease"] is None
    # Healthy tag must be stripped when damage is present
    for s in out["visible_signs"]:
        assert "سليم" not in s and "healthy" not in s.lower()
    # Signs must be localized to Arabic
    assert any("ثقوب" in s for s in out["visible_signs"])
    assert any("اصفرار" in s for s in out["visible_signs"])
    # Synthesized possible suggestion (low likelihood, no chemical sprays)
    assert len(out["candidates"]) >= 1
    assert out["candidates"][0]["disease_id"] == "leaf_chewing_pest"
    assert out["candidates"][0]["likelihood"] == "low"
    assert out["cure"]["chemical"] == []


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


def test_parse_diagnose_json_respects_vlm_uncertain():
    """When VLM explicitly returns diagnosis_status='uncertain', heuristic must NOT override it."""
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
    assert out["diagnosis_status"] == "uncertain"
    assert out["likely_disease"] is None
    assert out["cure"]["chemical"] == []
    assert out["needs_better_photo"] is True


def test_parse_diagnose_json_marker_suggestions_keep_uncertain():
    """When VLM says uncertain with empty candidates, marker match adds possible suggestions only."""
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
    assert out["diagnosis_status"] == "uncertain"
    assert out["likely_disease"] is None
    assert out["candidates"][0]["disease_id"] == "olive_peacock_spot"
    assert out["candidates"][0]["likelihood"] == "low"
    assert out["cure"]["chemical"] == []


def test_parse_diagnose_json_repairs_truncated_json():
    """Truncated JSON output from VLM should be repaired cleanly without crashing."""
    truncated = '{"is_plant": true, "crop": "olive", "diagnosis_status": "preliminary", "likely_disease": "Peacock spot", "confidence": 0.82, "visible_signs": ["dark spots", "yellow halo"], "candidates": [{"disease_id": "olive_peacock_spot", "display_name": "Peacock spot", "likelihood": "high", "matching_signs": "spots"}], "symptoms": ["spots"], "cure": {"organic": ["Prune"], "chemical": ['
    out = _parse_diagnose_json(truncated, "en")
    assert out["is_plant"] is True
    assert out["diagnosis_status"] == "preliminary"
    assert out["likely_disease"] == "Peacock spot"
    assert out["engine"] == "vlm"
