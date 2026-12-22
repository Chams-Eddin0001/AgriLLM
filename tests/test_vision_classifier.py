"""Unit tests for VisionClassifier, shared preprocessing, and diagnosis gating rules."""

from __future__ import annotations

import base64
import io
import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from PIL import Image

from agrillm.inference.llm_backend import _run_classifier_diagnose
from agrillm.inference.vision_classifier import (
    VisionClassifier,
    preprocess_image,
)
from agrillm.inference.vision_preprocess import (
    pad_to_square,
    preprocess_image_tta,
)


def _create_mock_torchscript_model(num_classes: int = 5) -> torch.jit.ScriptModule:
    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.pool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(3, num_classes)

        def forward(self, x):
            x = self.pool(x).flatten(1)
            return self.fc(x)

    net = TinyNet()
    dummy = torch.randn(1, 3, 224, 224)
    return torch.jit.trace(net, dummy)


def test_preprocess_image_pad_to_square_and_exif():
    # Non-square image with red edge lesion on far left: pad_to_square preserves all pixels
    img = Image.new("RGB", (400, 100), (34, 139, 34))
    for x in range(10):
        for y in range(100):
            img.putpixel((x, y), (220, 20, 20))
    sq = pad_to_square(img)
    assert sq.size == (400, 400)
    # Red lesion at x=5 must survive at y=155 (centered vertically, not cropped off horizontally)
    r, g, b = sq.getpixel((5, 160))
    assert r > 180 and g < 60

    tensor = preprocess_image(img, target_size=224)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32

    tta = preprocess_image_tta(img, target_size=224)
    assert tta.shape == (2, 3, 224, 224)


def test_vision_classifier_predict_crop_filter_and_unsupported_crop(tmp_path):
    model = _create_mock_torchscript_model(num_classes=5)
    pt_path = tmp_path / "model.pt"
    model.save(str(pt_path))

    classes = ["olive_knot", "olive_peacock_spot", "tomato_early_blight", "tomato_healthy", "unknown"]
    crop_map = {
        "olive_knot": "olive",
        "olive_peacock_spot": "olive",
        "tomato_early_blight": "tomato",
        "tomato_healthy": "tomato",
        "unknown": "unknown",
    }
    classifier = VisionClassifier(pt_path, {"classes": classes, "crop_map": crop_map})

    img = Image.new("RGB", (224, 224), (34, 139, 34))
    preds = classifier.predict(img, top_k=3)
    assert len(preds) == 3
    assert all("class_id" in p and "probability" in p for p in preds)

    # Supported crop: restricts to olive + unknown (never tomato)
    assert classifier.is_crop_supported("olive") is True
    olive_preds = classifier.predict(img, crop="olive", top_k=3)
    assert len(olive_preds) == 3
    assert all(p["class_id"].startswith("olive_") or p["class_id"] == "unknown" for p in olive_preds)

    # Unsupported crop: must NOT silently fall back to all classes
    assert classifier.is_crop_supported("barley") is False
    assert classifier.predict(img, crop="barley", top_k=3) == []


def test_format_candidates_healthy_unknown_and_uncertain_rules(tmp_path):
    model = _create_mock_torchscript_model(num_classes=4)
    pt_path = tmp_path / "model.pt"
    model.save(str(pt_path))

    classes = ["olive_knot", "olive_peacock_spot", "olive_healthy", "unknown"]
    classifier = VisionClassifier(pt_path, classes)

    # High probability disease match -> preliminary
    mock_preds = [
        {"class_id": "olive_knot", "crop": "olive", "probability": 0.85},
        {"class_id": "olive_peacock_spot", "crop": "olive", "probability": 0.10},
    ]
    status, candidates, likely_disease, conf = classifier.format_candidates(mock_preds, lang="ar")
    assert status == "preliminary"
    assert likely_disease is not None
    assert conf == 0.85
    assert candidates[0]["disease_id"] == "olive_knot"
    assert candidates[0]["likelihood"] == "high"

    # Ambiguous / close probabilities -> uncertain
    ambig_preds = [
        {"class_id": "olive_knot", "crop": "olive", "probability": 0.45},
        {"class_id": "olive_peacock_spot", "crop": "olive", "probability": 0.42},
    ]
    status, _, likely_disease, _ = classifier.format_candidates(ambig_preds, lang="ar")
    assert status == "uncertain"
    assert likely_disease is None

    # Healthy below threshold (0.75 < 0.85) -> uncertain (never prematurely healthy!)
    low_healthy = [
        {"class_id": "olive_healthy", "crop": "olive", "probability": 0.75, "disease_prob_sum": 0.20},
        {"class_id": "olive_knot", "crop": "olive", "probability": 0.15},
    ]
    status, _, likely_disease, _ = classifier.format_candidates(low_healthy, lang="en")
    assert status == "uncertain"
    assert likely_disease is None

    # Healthy above 0.85 BUT summed disease prob too high (> 0.12) -> uncertain
    high_disease_sum = [
        {"class_id": "olive_healthy", "crop": "olive", "probability": 0.86, "disease_prob_sum": 0.14},
        {"class_id": "olive_knot", "crop": "olive", "probability": 0.08},
    ]
    status, _, likely_disease, _ = classifier.format_candidates(high_disease_sum, lang="en")
    assert status == "uncertain"

    # Truly healthy (>= 0.85 and disease_prob_sum <= 0.12) -> healthy
    truly_healthy = [
        {"class_id": "olive_healthy", "crop": "olive", "probability": 0.91, "disease_prob_sum": 0.07},
        {"class_id": "olive_knot", "crop": "olive", "probability": 0.04},
    ]
    status, _, likely_disease, _ = classifier.format_candidates(truly_healthy, lang="en")
    assert status == "healthy"
    assert likely_disease is None

    # Top class is unknown -> uncertain (never guess a disease)
    unk_preds = [
        {"class_id": "unknown", "crop": "unknown", "probability": 0.92},
        {"class_id": "olive_knot", "crop": "olive", "probability": 0.05},
    ]
    status, _, likely_disease, _ = classifier.format_candidates(unk_preds, lang="en")
    assert status == "uncertain"
    assert likely_disease is None


def test_run_classifier_diagnose_engine_top_probs_and_unsupported_crop(tmp_path):
    model = _create_mock_torchscript_model(num_classes=4)
    pt_path = tmp_path / "model.pt"
    model.save(str(pt_path))

    classes = ["olive_knot", "olive_peacock_spot", "olive_healthy", "unknown"]
    crop_map = {c: ("unknown" if c == "unknown" else "olive") for c in classes}
    classifier = VisionClassifier(pt_path, {"classes": classes, "crop_map": crop_map})

    buf = io.BytesIO()
    Image.new("RGB", (128, 96), (50, 140, 40)).save(buf, format="JPEG")
    img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    # Supported crop path returns engine="classifier" and top_probabilities
    out = _run_classifier_diagnose(classifier, None, img_b64, crop="olive", lang_eff="en")
    assert out["engine"] == "classifier"
    assert isinstance(out["top_probabilities"], list)
    assert len(out["top_probabilities"]) == 3

    # Unsupported crop path returns explicit message & uncertain status
    unsup = _run_classifier_diagnose(classifier, None, img_b64, crop="barley", lang_eff="en")
    assert unsup["engine"] == "classifier"
    assert unsup["diagnosis_status"] == "uncertain"
    assert unsup["likely_disease"] is None
    assert unsup["top_probabilities"] == []
    assert "crop not supported by the photo classifier" in (unsup.get("note") or "")
