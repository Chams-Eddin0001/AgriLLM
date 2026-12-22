"""Phase 5/7 tests: verified-only user_label export, macro-F1/healthy-miss promotion gate, no auto-promote without baseline, and rollback."""

from __future__ import annotations

import numpy as np
from PIL import Image

from agrillm.webapi.db import get_conn, init_db
from scripts.export_vision_dataset import export_verified_dataset
from scripts.vision_registry import (
    compute_classification_metrics,
    register_and_maybe_promote,
    register_baseline,
    rollback_version,
    should_promote,
)


def test_export_only_verified_and_consented_with_user_label(tmp_path, monkeypatch):
    db_path = tmp_path / "p7exp.sqlite3"
    monkeypatch.setenv("AGRILLM_DB_PATH", str(db_path))
    init_db(db_path)

    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    for name in ("verified_ok.jpg", "pending.jpg", "no_consent.jpg", "wrong_no_label.jpg"):
        Image.new("RGB", (16, 16), (10, 100, 10)).save(img_dir / name, format="JPEG")

    with get_conn(db_path) as conn:
        conn.execute(
            "INSERT INTO users (id, email, display_name, password_hash, created_at) VALUES ('u1', 'u1@e.com', 'U1', 'x', '2026-01-01')"
        )
        conn.execute(
            "INSERT INTO vision_submissions (id, user_id, image_path, model_version, predicted_label, confidence, user_label, consent_to_train, review_status, created_at) "
            "VALUES ('s1', 'u1', ?, 'v1', 'tomato_early_blight', 0.4, 'tomato_early_blight', 1, 'verified', '2026-01-01')",
            (str(img_dir / "verified_ok.jpg"),),
        )
        conn.execute(
            "INSERT INTO vision_submissions (id, user_id, image_path, model_version, predicted_label, confidence, user_label, consent_to_train, review_status, created_at) "
            "VALUES ('s2', 'u1', ?, 'v1', 'olive_knot', 0.3, 'olive_knot', 1, 'pending', '2026-01-01')",
            (str(img_dir / "pending.jpg"),),
        )
        conn.execute(
            "INSERT INTO vision_submissions (id, user_id, image_path, model_version, predicted_label, confidence, user_label, consent_to_train, review_status, created_at) "
            "VALUES ('s3', 'u1', ?, 'v1', 'olive_knot', 0.9, 'olive_knot', 0, 'verified', '2026-01-01')",
            (str(img_dir / "no_consent.jpg"),),
        )
        # Wrong prediction where user gave NO corrected user_label -> must NEVER fall back to predicted_label
        conn.execute(
            "INSERT INTO vision_submissions (id, user_id, image_path, model_version, predicted_label, confidence, user_label, consent_to_train, review_status, created_at) "
            "VALUES ('s5', 'u1', ?, 'v1', 'olive_knot', 0.9, NULL, 1, 'verified', '2026-01-01')",
            (str(img_dir / "wrong_no_label.jpg"),),
        )
        # Deleted photo (file missing on disk)
        conn.execute(
            "INSERT INTO vision_submissions (id, user_id, image_path, model_version, predicted_label, confidence, user_label, consent_to_train, review_status, created_at) "
            "VALUES ('s4', 'u1', ?, 'v1', 'olive_knot', 0.9, 'olive_knot', 1, 'verified', '2026-01-01')",
            (str(img_dir / "deleted_missing.jpg"),),
        )

    out_dir = tmp_path / "ds"
    manifest = export_verified_dataset("v2", out_dir=out_dir)
    assert manifest["total_exported"] == 1
    assert manifest["class_counts"] == {"tomato_early_blight": 1}


def test_metrics_promotion_gate_no_auto_promote_and_rollback(tmp_path):
    classes = ["healthy", "blight"]
    y_true = [0, 0, 1, 1]
    y_probs_v1 = np.array([[0.8, 0.2], [0.6, 0.4], [0.4, 0.6], [0.7, 0.3]])  # 3/4 = 0.75
    m_v1 = compute_classification_metrics(y_true, y_probs_v1, classes)
    assert m_v1["overall_accuracy"] == 0.75
    assert "macro_f1" in m_v1
    assert m_v1["diseased_as_healthy_rate"] == 0.5

    # NEVER auto-promote when there is no baseline champion
    ok_nobase, _ = should_promote(m_v1, None)
    assert ok_nobase is False

    # Regression on class 'blight' rejected
    y_probs_bad = np.array([[0.9, 0.1], [0.9, 0.1], [0.9, 0.1], [0.9, 0.1]])
    m_bad = compute_classification_metrics(y_true, y_probs_bad, classes)
    ok_bad, _ = should_promote(m_bad, m_v1)
    assert ok_bad is False

    # Improved macro-F1 & lower healthy-miss rate promoted
    y_probs_v2 = np.array([[0.9, 0.1], [0.85, 0.15], [0.1, 0.9], [0.2, 0.8]])
    m_v2 = compute_classification_metrics(y_true, y_probs_v2, classes)
    ok_good, _ = should_promote(m_v2, m_v1)
    assert ok_good is True

    # Register baseline champion explicitly first, then test promotion & rollback
    onnx_v1 = tmp_path / "v1.onnx"
    onnx_v2 = tmp_path / "v2.onnx"
    cls_json = tmp_path / "classes.json"
    onnx_v1.write_bytes(b"ONNX_V1")
    onnx_v2.write_bytes(b"ONNX_V2")
    cls_json.write_text('{"classes": ["healthy", "blight"]}', encoding="utf-8")

    reg = tmp_path / "reg"
    act = tmp_path / "act"

    # Without baseline, register_and_maybe_promote must NOT promote
    promoted_init, _ = register_and_maybe_promote("v_unbaselined", onnx_v1, cls_json, m_v1, registry_dir=reg, active_dir=act)
    assert promoted_init is False
    assert not (act / "vision_classifier.onnx").exists()

    # Register v1 explicitly as baseline champion
    register_baseline("v1", onnx_v1, cls_json, m_v1, registry_dir=reg, active_dir=act)
    assert (act / "vision_classifier.onnx").read_bytes() == b"ONNX_V1"

    # Now v2 beats v1 on macro-F1 and healthy-miss rate -> promoted
    promoted_v2, _ = register_and_maybe_promote("v2", onnx_v2, cls_json, m_v2, registry_dir=reg, active_dir=act)
    assert promoted_v2 is True
    assert (act / "vision_classifier.onnx").read_bytes() == b"ONNX_V2"

    rollback_version("v1", registry_dir=reg, active_dir=act)
    assert (act / "vision_classifier.onnx").read_bytes() == b"ONNX_V1"
