"""Phase 6 tests: word-boundary disease heuristics, temperature scaling, opt-in vision data engine, and active-learning admin review."""

from __future__ import annotations

import io
import json

from fastapi.testclient import TestClient
from PIL import Image

from agrillm.inference.llm_backend import _has_keyword_boundary, _parse_diagnose_json
from agrillm.inference.server import create_app


def test_word_boundary_prevents_substring_false_positives():
    # 'hole' must NOT match 'whole'
    assert _has_keyword_boundary("The whole plant looks green and healthy", {"hole", "holes"}) is False
    assert _has_keyword_boundary("There is a hole on the lower leaf", {"hole", "holes"}) is True

    raw = json.dumps({
        "is_plant": True,
        "crop": "olive",
        "likely_disease": None,
        "confidence": 0.9,
        "visible_signs": ["whole green leaf"],
        "candidates": [],
        "diagnosis_status": "healthy",
        "symptoms": [],
        "cure": {"organic": [], "chemical": [], "prevention": []},
        "needs_better_photo": False,
    })
    out = _parse_diagnose_json(raw, "en")
    assert out["diagnosis_status"] == "healthy"


def test_vision_data_engine_opt_in_and_active_learning_queue(tmp_path, monkeypatch):
    monkeypatch.setenv("AGRILLM_DB_PATH", str(tmp_path / "p6v.sqlite3"))
    monkeypatch.setenv("AGRILLM_USER_DATA_DIR", str(tmp_path / "users"))
    monkeypatch.setenv("AGRILLM_ADMIN_TEST_KEY", "secret-admin-key")
    app = create_app()

    img = Image.new("RGB", (32, 32), (30, 120, 30))
    buf = io.BytesIO()
    img.save(buf, format="JPEG")
    jpg_bytes = buf.getvalue()

    with TestClient(app) as client:
        up1 = client.post("/api/uploads/photo", files={"file": ("a.jpg", jpg_bytes, "image/jpeg")}).json()
        up2 = client.post("/api/uploads/photo", files={"file": ("b.jpg", jpg_bytes, "image/jpeg")}).json()

        # Without consent_to_train=True -> NOT stored
        no_consent = client.post(
            "/api/vision/feedback",
            json={
                "attachment_id": up1["attachment_id"],
                "is_correct": True,
                "predicted_label": "tomato_healthy",
                "confidence": 0.9,
                "consent_to_train": False,
            },
        )
        assert no_consent.status_code == 200
        assert no_consent.json()["stored_for_training"] is False

        # With consent_to_train=True: sample 1 (high conf, agreed) and sample 2 (low conf, disagreed)
        s1 = client.post(
            "/api/vision/feedback",
            json={
                "attachment_id": up1["attachment_id"],
                "is_correct": True,
                "predicted_label": "tomato_healthy",
                "confidence": 0.92,
                "consent_to_train": True,
            },
        )
        assert s1.json()["stored_for_training"] is True

        s2 = client.post(
            "/api/vision/feedback",
            json={
                "attachment_id": up2["attachment_id"],
                "is_correct": False,
                "predicted_label": "tomato_healthy",
                "user_label": "tomato_early_blight",
                "confidence": 0.35,
                "consent_to_train": True,
            },
        )
        assert s2.json()["stored_for_training"] is True

        # Non-admin rejected
        assert client.get("/api/admin/vision/submissions").status_code == 403

        # Admin sees active-learning order (disagreed + low confidence first)
        q = client.get("/api/admin/vision/submissions", headers={"x-admin-key": "secret-admin-key"}).json()["submissions"]
        assert len(q) == 2
        assert q[0]["id"] == s2.json()["submission_id"]

        # Admin verifies submission
        rev = client.patch(
            f"/api/admin/vision/submissions/{s2.json()['submission_id']}",
            json={"review_status": "verified", "user_label": "tomato_early_blight"},
            headers={"x-admin-key": "secret-admin-key"},
        )
        assert rev.status_code == 200
        assert rev.json()["submission"]["review_status"] == "verified"
