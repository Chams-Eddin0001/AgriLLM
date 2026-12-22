"""
Lightweight vision classifier for plant disease identification.

Runs in <150ms on CPU using ONNX Runtime (.onnx) or PyTorch / TorchScript (.pt).
Uses shared preprocessing (`vision_preprocess.py`: EXIF transpose -> RGB -> pad to
square -> resize 224 -> ImageNet normalize, optional horizontal-flip TTA), calibrated
temperature scaling, config-driven thresholds, strict crop support checking, and
conservative healthy / unknown / uncertain gating.
"""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from PIL import Image

from agrillm.inference.disease_catalog import (
    CROP_DISEASES,
    is_review_required,
    normalize_crop_key,
)
from agrillm.inference.vision_preprocess import (
    preprocess_image,
    preprocess_image_tta,
)

logger = logging.getLogger(__name__)

DEFAULT_THRESHOLDS_PATH = Path(__file__).resolve().parents[3] / "configs" / "vision_thresholds.json"

DEFAULT_THRESHOLDS: dict[str, Any] = {
    "temperature": 1.35,
    "healthy_min_prob": 0.85,
    "healthy_max_disease_sum": 0.12,
    "preliminary_min_prob": 0.65,
    "preliminary_min_margin": 0.15,
    "unknown_min_prob": 0.40,
    "use_tta": True,
    "img_size": 224,
}


def load_vision_thresholds(config_path: Optional[str | Path] = None) -> dict[str, Any]:
    """Load calibrated classifier thresholds from configs/vision_thresholds.json."""
    out = dict(DEFAULT_THRESHOLDS)
    path = Path(config_path) if config_path else Path(os.environ.get("AGRILLM_VISION_THRESHOLDS", DEFAULT_THRESHOLDS_PATH))
    if path.exists():
        try:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                out.update(loaded)
        except Exception as exc:
            logger.warning("Failed to load %s: %s; using defaults", path, exc)
    return out


def _is_healthy_class(class_id: str) -> bool:
    low = class_id.lower()
    return low == "healthy" or low.endswith("_healthy")


def photo_guidance_message(lang: str) -> str:
    if lang == "ar":
        return "يرجى التقاط صورة أوضح: ورقة واحدة مصابة، قريبة من الأعراض، في ضوء النهار وبتركيز واضح."
    if lang == "fr":
        return "Veuillez prendre une photo plus nette : une seule feuille, gros plan sur la lésion, à la lumière du jour et bien mise au point."
    return "Please take a clearer photo: one leaf, close-up of the lesion, in daylight and in focus."


def unsupported_crop_message(lang: str) -> str:
    if lang == "ar":
        return "المحصول المحدد غير مدعوم حالياً في مصنّف الصور (crop not supported by the photo classifier)."
    if lang == "fr":
        return "Culture non prise en charge par le classificateur d'images (crop not supported by the photo classifier)."
    return "crop not supported by the photo classifier"


class VisionClassifier:
    """
    Sub-second vision classifier engine.
    Supports ONNX Runtime (.onnx) and TorchScript / PyTorch (.pt).
    """

    def __init__(
        self,
        model_path: str | Path,
        classes: list[str] | dict[str, Any],
        device: str = "cpu",
        thresholds_path: Optional[str | Path] = None,
    ):
        self.model_path = Path(model_path)
        self.device = torch.device(device)
        self.classes: list[str] = classes if isinstance(classes, list) else classes.get("classes", [])
        self.crop_map: dict[str, str] = (
            classes.get("crop_map", {}) if isinstance(classes, dict) else {}
        )

        cfg = load_vision_thresholds(thresholds_path)
        if isinstance(classes, dict):
            if isinstance(classes.get("thresholds"), dict):
                cfg.update(classes["thresholds"])
            if "temperature" in classes:
                cfg["temperature"] = float(classes["temperature"])
            if "img_size" in classes:
                cfg["img_size"] = int(classes["img_size"])

        self.temperature: float = max(0.2, float(cfg.get("temperature", 1.35)))
        self.healthy_min_prob: float = float(cfg.get("healthy_min_prob", 0.85))
        self.healthy_max_disease_sum: float = float(cfg.get("healthy_max_disease_sum", 0.12))
        self.preliminary_min_prob: float = float(cfg.get("preliminary_min_prob", 0.65))
        self.preliminary_min_margin: float = float(cfg.get("preliminary_min_margin", 0.15))
        self.unknown_min_prob: float = float(cfg.get("unknown_min_prob", 0.40))
        self.use_tta: bool = bool(cfg.get("use_tta", True))
        self.img_size: int = int(cfg.get("img_size", 224))

        self.model = None
        self.onnx_session = None

        if str(self.model_path).endswith(".onnx"):
            try:
                import onnxruntime as ort

                self.onnx_session = ort.InferenceSession(
                    str(self.model_path), providers=["CPUExecutionProvider"]
                )
            except ImportError as exc:
                raise RuntimeError("onnxruntime is required to run .onnx vision models") from exc
        else:
            try:
                self.model = torch.jit.load(str(self.model_path), map_location=self.device)
                self.model.eval()
            except Exception:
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
            "checkpoints/vision_classifier.onnx",
            "checkpoints/vision_classifier.pt",
        ]
        chosen_model = None
        for p in candidate_paths:
            if p and Path(p).exists():
                chosen_model = Path(p)
                break

        if not chosen_model:
            return None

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
                except Exception as exc:
                    logger.warning("Failed to parse classes JSON %s: %s", cp, exc)

        if not chosen_classes:
            return None

        try:
            return cls(chosen_model, chosen_classes)
        except Exception as exc:
            logger.exception("Failed to initialize VisionClassifier from %s: %s", chosen_model, exc)
            return None

    def supported_crops(self) -> set[str]:
        """Return canonical crop keys that have dedicated classes in this model."""
        if not self.crop_map:
            return set()
        return {
            v for v in self.crop_map.values()
            if v and v not in ("general", "unknown")
        }

    def is_crop_supported(self, crop: Optional[str]) -> bool:
        """
        Return True if crop is None/empty (auto-detect) OR if the selected crop
        has dedicated classes in this classifier.
        """
        if not crop or not crop.strip():
            return True
        norm_crop = normalize_crop_key(crop)
        if not norm_crop:
            return False
        if not self.crop_map:
            return True
        supported = self.supported_crops()
        if norm_crop == "watermelon" and "zucchini" in supported:
            return True
        return norm_crop in supported

    def _run_logits(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.onnx_session is not None:
            input_name = self.onnx_session.get_inputs()[0].name
            outputs = self.onnx_session.run(None, {input_name: tensor.numpy()})
            return torch.from_numpy(outputs[0])
        with torch.no_grad():
            logits = self.model(tensor.to(self.device))
            if isinstance(logits, tuple):
                logits = logits[0]
            return logits.cpu()

    def predict(
        self,
        image: Image.Image,
        crop: Optional[str] = None,
        top_k: int = 3,
        use_tta: Optional[bool] = None,
    ) -> list[dict[str, Any]]:
        """
        Run inference on image, apply strict crop filtering if specified,
        and return top-k candidates with calibrated probabilities.
        Returns [] if `crop` is specified and unsupported by the classifier.
        """
        if crop and crop.strip() and not self.is_crop_supported(crop):
            return []

        tta = self.use_tta if use_tta is None else use_tta
        tensor = preprocess_image_tta(image, target_size=self.img_size) if tta else preprocess_image(image, target_size=self.img_size)
        logits = self._run_logits(tensor)
        if logits.ndim == 2 and logits.shape[0] > 1:
            logits = logits.mean(dim=0, keepdim=True)

        probs = torch.softmax(logits / self.temperature, dim=-1).squeeze(0).numpy()

        norm_crop = normalize_crop_key(crop)
        valid_indices = list(range(len(self.classes)))

        if norm_crop and self.crop_map:
            crop_indices = [
                i
                for i, c in enumerate(self.classes)
                if self.crop_map.get(c) in (norm_crop, "general", "unknown")
                or (norm_crop == "watermelon" and self.crop_map.get(c) in ("watermelon", "zucchini"))
            ]
            if not crop_indices:
                return []
            valid_indices = crop_indices

        # Sum probability mass across all disease (non-healthy, non-unknown) classes in valid_indices
        disease_prob_sum = float(sum(
            float(probs[i])
            for i in valid_indices
            if not _is_healthy_class(self.classes[i]) and self.classes[i].lower() != "unknown"
        ))

        ranked = sorted(valid_indices, key=lambda i: float(probs[i]), reverse=True)
        results = []
        for rank_idx, idx in enumerate(ranked[:top_k]):
            class_name = self.classes[idx]
            p = float(probs[idx])
            item: dict[str, Any] = {
                "class_id": class_name,
                "crop": self.crop_map.get(class_name, norm_crop),
                "probability": round(p, 4),
            }
            if rank_idx == 0:
                item["disease_prob_sum"] = round(disease_prob_sum, 4)
            results.append(item)
        return results

    def format_candidates(
        self,
        predictions: list[dict[str, Any]],
        lang: str = "ar",
    ) -> tuple[str, list[dict[str, Any]], Optional[str], float]:
        """
        Convert raw class predictions into user-facing candidates, certainty status,
        and likely_disease string using calibrated gating thresholds.
        """
        if not predictions:
            return "uncertain", [], None, 0.0

        top = predictions[0]
        top_prob = float(top["probability"])
        second_prob = float(predictions[1]["probability"]) if len(predictions) > 1 else 0.0

        candidates: list[dict[str, Any]] = []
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
            "unknown": (
                "غير معروف / خارج نطاق المحاصيل المدعومة",
                "Inconnu / hors cultures prises en charge",
                "Unknown / out-of-scope image",
                "الصورة غير واضحة أو ليست لورقة محصول مدعوم",
            ),
        }
        for p in predictions:
            cid = p["class_id"]
            crop_key = p.get("crop")
            display_name = cid
            matching_signs = ""
            if cid in general_labels:
                ar_n, fr_n, en_n, cues = general_labels[cid]
                display_name = ar_n if lang == "ar" else (fr_n if lang == "fr" else en_n)
                matching_signs = cues
            elif _is_healthy_class(cid):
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
            cand: dict[str, Any] = {
                "disease_id": cid,
                "display_name": display_name,
                "likelihood": lik,
                "matching_signs": matching_signs,
                "probability": p["probability"],
            }
            if is_review_required(cid):
                cand["review_required"] = True
            candidates.append(cand)

        # Reject / request better photo when top class is unknown
        if top["class_id"].lower() == "unknown":
            return "uncertain", candidates, None, top_prob

        # Say "healthy" ONLY if p(healthy) >= threshold AND summed disease probability is low
        is_healthy = _is_healthy_class(top["class_id"])
        if is_healthy:
            disease_sum = top.get("disease_prob_sum")
            if disease_sum is None:
                disease_sum = sum(
                    float(p["probability"])
                    for p in predictions
                    if not _is_healthy_class(p["class_id"]) and p["class_id"].lower() != "unknown"
                )
            if top_prob >= self.healthy_min_prob and float(disease_sum) <= self.healthy_max_disease_sum:
                return "healthy", candidates, None, top_prob
            return "uncertain", candidates, None, top_prob

        # Confident preliminary disease match
        if top_prob >= self.preliminary_min_prob and (top_prob - second_prob) >= self.preliminary_min_margin:
            likely_name = candidates[0]["display_name"]
            return "preliminary", candidates, likely_name, top_prob

        # Low confidence or ambiguous -> uncertain (never guess a disease)
        return "uncertain", candidates, None, top_prob
