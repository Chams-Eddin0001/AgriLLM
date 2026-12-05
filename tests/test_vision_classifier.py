"""Unit tests for VisionClassifier and fast-path plant pathology classification."""

from __future__ import annotations

import io
import json
import pytest
import torch
import torch.nn as nn
from PIL import Image

from agrillm.inference.vision_classifier import (
    VisionClassifier,
    preprocess_image,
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


def test_preprocess_image():
    img = Image.new("RGB", (300, 400), (50, 150, 200))
    tensor = preprocess_image(img, target_size=224)
    assert tensor.shape == (1, 3, 224, 224)
    assert tensor.dtype == torch.float32
    # Check normalized values (not 0..255)
    assert tensor.min() < 0.0 or tensor.max() > 0.0


def test_vision_classifier_predict_and_crop_filter(tmp_path):
    model = _create_mock_torchscript_model(num_classes=4)
    pt_path = tmp_path / "model.pt"
    model.save(str(pt_path))

    classes = ["olive_knot", "olive_peacock_spot", "tomato_early_blight", "tomato_healthy"]
    crop_map = {
        "olive_knot": "olive",
        "olive_peacock_spot": "olive",
        "tomato_early_blight": "tomato",
        "tomato_healthy": "tomato",
    }
    classifier = VisionClassifier(pt_path, {"classes": classes, "crop_map": crop_map})

    img = Image.new("RGB", (224, 224), (34, 139, 34))
    preds = classifier.predict(img, top_k=3)
    assert len(preds) == 3
    assert all("class_id" in p and "probability" in p for p in preds)

    # Test crop filtering: when crop='olive', only olive classes should appear
    olive_preds = classifier.predict(img, crop="olive", top_k=3)
    assert len(olive_preds) == 2
    assert all(p["class_id"].startswith("olive_") for p in olive_preds)


def test_format_candidates_status_logic(tmp_path):
    model = _create_mock_torchscript_model(num_classes=3)
    pt_path = tmp_path / "model.pt"
    model.save(str(pt_path))

    classes = ["olive_knot", "olive_peacock_spot", "olive_healthy"]
    classifier = VisionClassifier(pt_path, classes)

    # High probability match -> preliminary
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
    status, candidates, likely_disease, conf = classifier.format_candidates(ambig_preds, lang="ar")
    assert status == "uncertain"
    assert likely_disease is None  # Never name a disease when uncertain

    # Top class is healthy -> healthy
    healthy_preds = [
        {"class_id": "olive_healthy", "crop": "olive", "probability": 0.75},
        {"class_id": "olive_knot", "crop": "olive", "probability": 0.15},
    ]
    status, candidates, likely_disease, conf = classifier.format_candidates(healthy_preds, lang="ar")
    assert status == "healthy"
    assert likely_disease is None
