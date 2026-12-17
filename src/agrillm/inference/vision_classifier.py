"""
Lightweight vision classifier for plant disease identification.

Runs in <150ms on CPU using PyTorch / TorchScript (.pt) or ONNX Runtime (.onnx).
Produces calibrated softmax probabilities across multi-crop plant pathology classes,
with crop-aware filtering and confidence gating.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from PIL import Image

from agrillm.inference.disease_catalog import (
    CROP_DISEASES,
    normalize_crop_key,
)

# Standard ImageNet mean and standard deviation
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_image(image: Image.Image, target_size: int = 224) -> torch.Tensor:
    """Preprocess PIL Image into a normalized [1, 3, target_size, target_size] torch tensor."""
    img = image.convert("RGB")
    # Resize keeping aspect ratio, then center crop
    w, h = img.size
    scale = target_size / min(w, h)
    new_w, new_h = int(w * scale), int(h * scale)
    img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

    # Center crop
    left = (new_w - target_size) // 2
    top = (new_h - target_size) // 2
    img = img.crop((left, top, left + target_size, top + target_size))

    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    # HWC to CHW
    arr = np.transpose(arr, (2, 0, 1))
    tensor = torch.from_numpy(arr).unsqueeze(0)  # [1, 3, 224, 224]
    return tensor


class VisionClassifier:
    """
    Sub-second vision classifier engine.
    Supports TorchScript (.pt), PyTorch state_dict, and ONNX models.
    """

    def __init__(
        self,
        model_path: str | Path,
        classes: list[str] | dict[str, Any],
        device: str = "cpu",
    ):
        self.model_path = Path(model_path)
        self.device = torch.device(device)
        self.classes = classes if isinstance(classes, list) else classes.get("classes", [])
        self.crop_map: dict[str, str] = (
            classes.get("crop_map", {}) if isinstance(classes, dict) else {}
        )
        self.temperature: float = (
            float(classes.get("temperature", 1.35)) if isinstance(classes, dict) else 1.35
        )
        self.model = None
        self.onnx_session = None

        if str(self.model_path).endswith(".onnx"):
            try:
                import onnxruntime as ort

                self.onnx_session = ort.InferenceSession(
                    str(self.model_path), providers=["CPUExecutionProvider"]
                )
            except ImportError:
                raise RuntimeError("onnxruntime is required to run .onnx vision models")
        else:
            # Load TorchScript or PyTorch module
            try:
                self.model = torch.jit.load(str(self.model_path), map_location=self.device)
                self.model.eval()
            except Exception:
                # Try regular torch.load
                self.model = torch.load(str(self.model_path), map_location=self.device)
                if hasattr(self.model, "eval"):
                    self.model.eval()

    @classmethod
    def load_if_exists(
        cls,
        model_path: Optional[str | Path] = None,
        classes_path: Optional[str | Path] = None,
    ) -> Optional["VisionClassifier"]:
        candidate_paths = [
            model_path,
            os.environ.get("AGRILLM_VISION_CLASSIFIER"),
            "checkpoints/vision_classifier.pt",
            "checkpoints/vision_classifier.onnx",
        ]
        chosen_model = None
        for p in candidate_paths:
            if p and Path(p).exists():
                chosen_model = Path(p)
                break

        if not chosen_model:
            return None

        # Look for classes JSON
        c_paths = [
            classes_path,
            chosen_model.with_suffix(".json"),
            chosen_model.parent / "vision_classifier_classes.json",
            "checkpoints/vision_classifier_classes.json",
        ]
        chosen_classes = None
        for cp in c_paths:
            if cp and Path(cp).exists():
                try:
                    with open(cp, encoding="utf-8") as f:
                        chosen_classes = json.load(f)
                    break
                except Exception:
                    pass

        if not chosen_classes:
            return None

        try:
            return cls(chosen_model, chosen_classes)
        except Exception:
            return None

    def predict(
        self,
        image: Image.Image,
        crop: Optional[str] = None,
        top_k: int = 3,
    ) -> list[dict[str, Any]]:
        """
        Run inference on image, apply crop filtering if specified,
        and return top-k candidates with calibrated probabilities.
        """
        tensor = preprocess_image(image)

        if self.onnx_session is not None:
            input_name = self.onnx_session.get_inputs()[0].name
            outputs = self.onnx_session.run(None, {input_name: tensor.numpy()})
            logits = torch.from_numpy(outputs[0])
        else:
            with torch.no_grad():
                logits = self.model(tensor.to(self.device))
                if isinstance(logits, tuple):
                    logits = logits[0]

        temp = max(0.2, float(getattr(self, "temperature", 1.35)))
        probs = torch.softmax(logits / temp, dim=-1).squeeze(0).cpu().numpy()

        norm_crop = normalize_crop_key(crop)
        valid_indices = list(range(len(self.classes)))

        # If farmer selected a crop, prioritize or filter to that crop's classes + general foliar classes
        if norm_crop and self.crop_map:
            crop_indices = [
                i
                for i, c in enumerate(self.classes)
                if self.crop_map.get(c) in (norm_crop, "general")
                or (norm_crop == "watermelon" and self.crop_map.get(c) in ("watermelon", "zucchini"))
            ]
            if crop_indices:
                valid_indices = crop_indices

        ranked = sorted(valid_indices, key=lambda i: float(probs[i]), reverse=True)
        results = []
        for idx in ranked[:top_k]:
            class_name = self.classes[idx]
            p = float(probs[idx])
            results.append({
                "class_id": class_name,
                "crop": self.crop_map.get(class_name, norm_crop),
                "probability": round(p, 4),
            })
        return results

    def format_candidates(
        self,
        predictions: list[dict[str, Any]],
        lang: str = "ar",
    ) -> tuple[str, list[dict[str, str]], Optional[str], float]:
        """
        Convert raw class predictions into user-facing candidates, certainty status,
        and likely_disease string.
        """
        if not predictions:
            return "uncertain", [], None, 0.0

        top = predictions[0]
        top_prob = top["probability"]
        second_prob = predictions[1]["probability"] if len(predictions) > 1 else 0.0

        candidates = []
        general_labels = {
            "leaf_chewing_pest": (
                "تآكل أو ثقوب ناتجة عن حشرات/يرقات قارضة",
                "Dégâts d'insectes défoliateurs / chenilles",
                "Leaf chewing pests / caterpillars",
                "ثقوب وتآكل نسيج الورقة أو وجود آفات قارضة",
            ),
            "shot_hole": (
                "مرض التثقب والغربالية",
                "Criblure foliaire",
                "Shot-hole leaf disease",
                "بقع نخرية دائرية تتساقط تاركةً ثقوباً بالورقة",
            ),
        }
        for p in predictions:
            cid = p["class_id"]
            crop_key = p.get("crop")
            # Look up localized name in CROP_DISEASES catalog or general/healthy labels
            display_name = cid
            matching_signs = ""
            if cid in general_labels:
                ar_n, fr_n, en_n, cues = general_labels[cid]
                display_name = ar_n if lang == "ar" else (fr_n if lang == "fr" else en_n)
                matching_signs = cues
            elif cid.endswith("_healthy") or cid == "healthy":
                display_name = (
                    "نبات سليم (بدون علامات مرضية)"
                    if lang == "ar"
                    else ("Plante saine (sans symptômes)" if lang == "fr" else "Healthy plant")
                )
                matching_signs = (
                    "أوراق خضراء سليمة دون بقع أو تآكل"
                    if lang == "ar"
                    else ("Feuillage sain sans taches" if lang == "fr" else "Healthy green foliage")
                )
            else:
                lookup_crops = [crop_key] if crop_key and crop_key in CROP_DISEASES else list(CROP_DISEASES.keys())
                for lk in lookup_crops:
                    for did, ar_name, fr_name, en_name, cues in CROP_DISEASES[lk]:
                        if did == cid:
                            display_name = ar_name if lang == "ar" else (fr_name if lang == "fr" else en_name)
                            matching_signs = cues
                            break
                    if display_name != cid:
                        break

            lik = "high" if p["probability"] >= 0.70 else ("medium" if p["probability"] >= 0.40 else "low")
            candidates.append({
                "disease_id": cid,
                "display_name": display_name,
                "likelihood": lik,
                "matching_signs": matching_signs,
            })

        # Decision thresholding
        is_healthy = "healthy" in top["class_id"].lower()
        if is_healthy and top_prob >= 0.60:
            return "healthy", candidates, None, top_prob

        # Confident preliminary match
        if top_prob >= 0.65 and (top_prob - second_prob) >= 0.15:
            likely_name = candidates[0]["display_name"]
            return "preliminary", candidates, likely_name, top_prob

        # Ambiguous / uncertain
        return "uncertain", candidates, None, top_prob
