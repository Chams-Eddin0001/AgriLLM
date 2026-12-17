#!/usr/bin/env python3
"""
Model registry, frozen held-out test metrics, promotion gate, and one-command rollback
for the AgriLLM plant-disease ONNX vision classifier.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np


def compute_classification_metrics(
    y_true: list[int],
    y_probs: np.ndarray,
    classes: list[str],
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute overall accuracy, per-class precision/recall, confusion matrix, and ECE."""
    n = len(y_true)
    num_classes = len(classes)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    preds = np.argmax(y_probs, axis=1)
    confs = np.max(y_probs, axis=1)

    for yt, yp in zip(y_true, preds):
        cm[yt, yp] += 1

    overall_acc = float(np.mean(preds == np.array(y_true))) if n > 0 else 0.0
    per_class: dict[str, dict[str, float]] = {}
    for i, cname in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        per_class[cname] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "support": int(cm[i, :].sum()),
        }

    # Expected Calibration Error (ECE)
    ece = 0.0
    if n > 0:
        bins = np.linspace(0.0, 1.0, n_bins + 1)
        y_arr = np.array(y_true)
        for b in range(n_bins):
            lo, hi = bins[b], bins[b + 1]
            mask = (confs > lo) & (confs <= hi) if b > 0 else (confs >= lo) & (confs <= hi)
            if np.any(mask):
                bin_acc = float(np.mean(preds[mask] == y_arr[mask]))
                bin_conf = float(np.mean(confs[mask]))
                ece += (np.sum(mask) / n) * abs(bin_acc - bin_conf)

    return {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "num_samples": n,
        "overall_accuracy": round(overall_acc, 4),
        "ece": round(float(ece), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def should_promote(
    candidate_metrics: dict[str, Any],
    current_metrics: Optional[dict[str, Any]],
    max_class_regression: float = 0.02,
) -> tuple[bool, str]:
    """
    Promote ONLY if candidate beats current overall accuracy on the frozen test set
    AND no class recall drops by more than `max_class_regression`.
    """
    if current_metrics is None:
        return True, "No existing champion metrics; promoting initial version."

    cand_acc = float(candidate_metrics.get("overall_accuracy", 0.0))
    curr_acc = float(current_metrics.get("overall_accuracy", 0.0))
    if cand_acc <= curr_acc:
        return False, f"Rejected: candidate accuracy {cand_acc:.4f} <= current {curr_acc:.4f}."

    curr_pc = current_metrics.get("per_class", {})
    cand_pc = candidate_metrics.get("per_class", {})
    for cls, stats in curr_pc.items():
        if stats.get("support", 0) == 0:
            continue
        old_rec = float(stats.get("recall", 0.0))
        new_rec = float(cand_pc.get(cls, {}).get("recall", 0.0))
        if old_rec - new_rec > max_class_regression:
            return False, f"Rejected: class '{cls}' recall regressed from {old_rec:.4f} to {new_rec:.4f}."

    return True, f"Promoted: accuracy improved {curr_acc:.4f} -> {cand_acc:.4f} with no per-class regressions."


def register_and_maybe_promote(
    version: str,
    onnx_path: str | Path,
    classes_path: str | Path,
    metrics: dict[str, Any],
    registry_dir: str | Path = "checkpoints/vision_registry",
    active_dir: str | Path = "checkpoints",
) -> tuple[bool, str]:
    reg = Path(registry_dir)
    ver_dir = reg / version
    ver_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_path, ver_dir / "vision_classifier.onnx")
    shutil.copy2(classes_path, ver_dir / "vision_classifier_classes.json")
    (ver_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    manifest_path = reg / "registry.json"
    registry = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"active": None, "versions": {}}

    current_metrics = None
    active_ver = registry.get("active")
    if active_ver and (reg / active_ver / "metrics.json").exists():
        current_metrics = json.loads((reg / active_ver / "metrics.json").read_text(encoding="utf-8"))

    ok, reason = should_promote(metrics, current_metrics)
    registry["versions"][version] = {
        "overall_accuracy": metrics["overall_accuracy"],
        "ece": metrics["ece"],
        "promoted": ok,
        "reason": reason,
    }
    if ok:
        registry["active"] = version
        act = Path(active_dir)
        act.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ver_dir / "vision_classifier.onnx", act / "vision_classifier.onnx")
        shutil.copy2(ver_dir / "vision_classifier_classes.json", act / "vision_classifier_classes.json")
        shutil.copy2(ver_dir / "metrics.json", act / "vision_classifier_metrics.json")

    manifest_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    return ok, reason


def rollback_version(
    version: str,
    registry_dir: str | Path = "checkpoints/vision_registry",
    active_dir: str | Path = "checkpoints",
) -> None:
    reg = Path(registry_dir)
    ver_dir = reg / version
    if not (ver_dir / "vision_classifier.onnx").exists():
        raise FileNotFoundError(f"Version {version} not found in {reg}")

    act = Path(active_dir)
    act.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ver_dir / "vision_classifier.onnx", act / "vision_classifier.onnx")
    if (ver_dir / "vision_classifier_classes.json").exists():
        shutil.copy2(ver_dir / "vision_classifier_classes.json", act / "vision_classifier_classes.json")
    if (ver_dir / "metrics.json").exists():
        shutil.copy2(ver_dir / "metrics.json", act / "vision_classifier_metrics.json")

    manifest_path = reg / "registry.json"
    if manifest_path.exists():
        registry = json.loads(manifest_path.read_text(encoding="utf-8"))
        registry["active"] = version
        manifest_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="AgriLLM Vision Model Registry")
    sub = parser.add_subparsers(dest="cmd", required=True)
    rb = sub.add_parser("rollback", help="Rollback active ONNX model to a previous version")
    rb.add_argument("--version", required=True)
    rb.add_argument("--registry_dir", default="checkpoints/vision_registry")
    rb.add_argument("--active_dir", default="checkpoints")
    args = parser.parse_args()
    if args.cmd == "rollback":
        rollback_version(args.version, args.registry_dir, args.active_dir)
        print(f"Rolled back active vision model to {args.version}")


if __name__ == "__main__":
    main()
