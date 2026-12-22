#!/usr/bin/env python3
"""
Model registry, frozen held-out test metrics, promotion gate, and one-command rollback
for the AgriLLM plant-disease ONNX vision classifier.

Policy:
  - NEVER auto-promote when no baseline champion exists in the registry.
  - Register the current active model as the baseline champion first, then
    promote a candidate ONLY if it beats baseline on frozen field macro-F1 AND
    does not worsen the diseased-predicted-as-healthy rate (nor regress any class
    recall by > max_class_regression).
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
    """Compute overall accuracy, macro-F1, diseased-as-healthy rate, per-class precision/recall, confusion matrix, and ECE."""
    n = len(y_true)
    num_classes = len(classes)
    cm = np.zeros((num_classes, num_classes), dtype=int)
    preds = np.argmax(y_probs, axis=1)
    confs = np.max(y_probs, axis=1)

    for yt, yp in zip(y_true, preds):
        cm[yt, yp] += 1

    overall_acc = float(np.mean(preds == np.array(y_true))) if n > 0 else 0.0
    per_class: dict[str, dict[str, float]] = {}
    f1_scores: list[float] = []
    for i, cname in enumerate(classes):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        support = int(cm[i, :].sum())
        if support > 0:
            f1_scores.append(f1)
        per_class[cname] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    macro_f1 = float(np.mean(f1_scores)) if f1_scores else 0.0

    # Diseased predicted as healthy rate
    healthy_indices = {i for i, c in enumerate(classes) if c.lower() == "healthy" or c.lower().endswith("_healthy")}
    unknown_indices = {i for i, c in enumerate(classes) if c.lower() == "unknown"}
    diseased_total = 0
    diseased_as_healthy = 0
    for yt, yp in zip(y_true, preds):
        if yt not in healthy_indices and yt not in unknown_indices:
            diseased_total += 1
            if int(yp) in healthy_indices:
                diseased_as_healthy += 1
    healthy_miss_rate = (diseased_as_healthy / diseased_total) if diseased_total > 0 else 0.0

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
        "macro_f1": round(macro_f1, 4),
        "diseased_as_healthy_rate": round(healthy_miss_rate, 4),
        "ece": round(float(ece), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _extract_healthy_miss_rate(metrics: dict[str, Any]) -> float:
    for key in ("diseased_as_healthy_gated_rate", "diseased_as_healthy_rate", "diseased_as_healthy_top1_rate"):
        if key in metrics and metrics[key] is not None:
            return float(metrics[key])
    return 0.0


def should_promote(
    candidate_metrics: dict[str, Any],
    current_metrics: Optional[dict[str, Any]],
    max_class_regression: float = 0.02,
) -> tuple[bool, str]:
    """
    Promote ONLY if:
      1. A baseline champion exists (never auto-promote when current_metrics is None).
      2. Candidate beats current frozen field macro-F1.
      3. Candidate does NOT worsen diseased-predicted-as-healthy rate.
      4. No class recall drops by more than `max_class_regression`.
    """
    if current_metrics is None:
        return False, "Rejected: no baseline champion exists in registry. Register baseline first; never auto-promote."

    cand_f1 = float(candidate_metrics.get("macro_f1", candidate_metrics.get("overall_accuracy", 0.0)))
    curr_f1 = float(current_metrics.get("macro_f1", current_metrics.get("overall_accuracy", 0.0)))
    if cand_f1 <= curr_f1:
        return False, f"Rejected: candidate macro-F1 {cand_f1:.4f} <= baseline {curr_f1:.4f}."

    cand_miss = _extract_healthy_miss_rate(candidate_metrics)
    curr_miss = _extract_healthy_miss_rate(current_metrics)
    if cand_miss > curr_miss:
        return False, f"Rejected: healthy-miss rate worsened {curr_miss:.4f} -> {cand_miss:.4f}."

    curr_pc = current_metrics.get("per_class", {})
    cand_pc = candidate_metrics.get("per_class", {})
    for cls, stats in curr_pc.items():
        if stats.get("support", 0) == 0:
            continue
        old_rec = float(stats.get("recall", 0.0))
        new_rec = float(cand_pc.get(cls, {}).get("recall", 0.0))
        if old_rec - new_rec > max_class_regression:
            return False, f"Rejected: class '{cls}' recall regressed from {old_rec:.4f} to {new_rec:.4f}."

    return True, (
        f"Promoted: frozen field macro-F1 improved {curr_f1:.4f} -> {cand_f1:.4f} "
        f"and healthy-miss rate {curr_miss:.4f} -> {cand_miss:.4f}."
    )


def register_baseline(
    version: str,
    onnx_path: str | Path,
    classes_path: str | Path,
    metrics: dict[str, Any],
    registry_dir: str | Path = "checkpoints/vision_registry",
    active_dir: str | Path = "checkpoints",
) -> None:
    """Explicitly register an existing champion model as the baseline in the registry."""
    reg = Path(registry_dir)
    ver_dir = reg / version
    ver_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(onnx_path, ver_dir / "vision_classifier.onnx")
    shutil.copy2(classes_path, ver_dir / "vision_classifier_classes.json")
    (ver_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    manifest_path = reg / "registry.json"
    registry = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"active": None, "versions": {}}
    registry["active"] = version
    registry["versions"][version] = {
        "overall_accuracy": metrics.get("overall_accuracy"),
        "macro_f1": metrics.get("macro_f1"),
        "diseased_as_healthy_rate": _extract_healthy_miss_rate(metrics),
        "ece": metrics.get("ece"),
        "promoted": True,
        "reason": "Registered explicitly as baseline champion.",
    }
    manifest_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")

    act = Path(active_dir)
    act.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ver_dir / "vision_classifier.onnx", act / "vision_classifier.onnx")
    shutil.copy2(ver_dir / "vision_classifier_classes.json", act / "vision_classifier_classes.json")
    shutil.copy2(ver_dir / "metrics.json", act / "vision_classifier_metrics.json")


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
        "overall_accuracy": metrics.get("overall_accuracy"),
        "macro_f1": metrics.get("macro_f1"),
        "diseased_as_healthy_rate": _extract_healthy_miss_rate(metrics),
        "ece": metrics.get("ece"),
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


def main() -> None:
    parser = argparse.ArgumentParser(description="Manage AgriLLM vision model registry")
    sub = parser.add_subparsers(dest="cmd", required=True)
    rb = sub.add_parser("rollback", help="Roll back active model to a registered version")
    rb.add_argument("--version", required=True)
    rb.add_argument("--registry_dir", default="checkpoints/vision_registry")
    rb.add_argument("--active_dir", default="checkpoints")
    args = parser.parse_args()
    if args.cmd == "rollback":
        rollback_version(args.version, args.registry_dir, args.active_dir)
        print(f"Rolled back active vision classifier to {args.version}")


if __name__ == "__main__":
    main()
