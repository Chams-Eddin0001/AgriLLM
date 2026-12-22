#!/usr/bin/env python3
"""
Phase 3: Evaluate a candidate or active vision classifier against `data/vision_frozen_test/`
(and optionally `data/vision_dataset_v3/test/`), plus compare against the OLD baseline model
(`checkpoints/vision_backup_20261218/` or `--old_model`) on overlapping classes.

Reports:
  - macro-F1, overall accuracy, field-only vs lab-only accuracy
  - per-class precision, recall, F1, support
  - confusion matrix
  - "diseased predicted as healthy" rate (top-1 healthy AND threshold-gated healthy)
  - unknown-rejection rate on `unknown` class (predicted `unknown` OR gated `uncertain`)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from agrillm.inference.vision_classifier import VisionClassifier


# Map old 28-class IDs to v3 canonical IDs ONLY where the disease is truly identical
OLD_TO_V3_EQUIVALENT = {
    "apple_healthy": "apple_healthy",
    "apple_scab": "apple_scab",
    "citrus_canker": "citrus_canker",
    "cucurbit_powdery_mildew": "cucurbit_powdery_mildew",
    "grape_black_rot": "grape_black_rot",
    "grape_esca": "grape_esca",
    "grape_healthy": "grape_healthy",
    "peach_healthy": "peach_healthy",
    "pepper_bacterial_spot": "pepper_bacterial_spot",
    "pepper_healthy": "pepper_healthy",
    "potato_early_blight": "potato_early_blight",
    "potato_healthy": "potato_healthy",
    "potato_late_blight": "potato_late_blight",
    "tomato_bacterial_spot": "tomato_bacterial_spot",
    "tomato_early_blight": "tomato_early_blight",
    "tomato_healthy": "tomato_healthy",
    "tomato_late_blight": "tomato_late_blight",
    "tomato_septoria": "tomato_septoria",
    "tomato_spider_mites": "tomato_spider_mites",
    "tomato_tylcv": "tomato_tylcv",
}


def load_domain_lookup(manifest_path: Path) -> dict[str, str]:
    if not manifest_path.exists():
        return {}
    out: dict[str, str] = {}
    with open(manifest_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[Path(row["rel_path"]).name] = row["domain"]
    return out


def collect_test_samples(test_dir: Path, manifest_path: Path | None = None) -> list[tuple[Path, str, str]]:
    domain_by_fn = load_domain_lookup(manifest_path) if manifest_path else {}
    samples: list[tuple[Path, str, str]] = []
    for cls_dir in sorted(test_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        cls_name = cls_dir.name
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
                samples.append((p, cls_name, domain_by_fn.get(p.name, "field")))
    return samples


def evaluate_classifier(
    clf: VisionClassifier,
    samples: list[tuple[Path, str, str]],
    label_remap: dict[str, str] | None = None,
    allowed_true_classes: set[str] | None = None,
) -> dict[str, Any]:
    filtered = [
        (p, c, d) for p, c, d in samples
        if allowed_true_classes is None or c in allowed_true_classes
    ]
    if not filtered:
        return {"num_samples": 0}

    y_true: list[str] = []
    y_pred: list[str] = []
    statuses: list[str] = []
    domains: list[str] = []

    for p, true_cls, dom in filtered:
        with Image.open(p) as im:
            preds = clf.predict(im, crop=None, top_k=3)
            status, _, _, _ = clf.format_candidates(preds, lang="en")
        top_cls = preds[0]["class_id"] if preds else "unknown"
        if label_remap is not None:
            top_cls = label_remap.get(top_cls, top_cls)
        y_true.append(true_cls)
        y_pred.append(top_cls)
        statuses.append(status)
        domains.append(dom)

    labels_sorted = sorted(set(y_true) | set(y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=sorted(set(y_true)), average="macro", zero_division=0))
    overall_acc = float(np.mean([yt == yp for yt, yp in zip(y_true, y_pred)]))

    field_idx = [i for i, d in enumerate(domains) if d == "field"]
    lab_idx = [i for i, d in enumerate(domains) if d == "lab"]
    field_acc = float(np.mean([y_true[i] == y_pred[i] for i in field_idx])) if field_idx else None
    lab_acc = float(np.mean([y_true[i] == y_pred[i] for i in lab_idx])) if lab_idx else None

    # Diseased predicted as healthy
    diseased_idx = [
        i for i, yt in enumerate(y_true)
        if "healthy" not in yt.lower() and yt != "unknown"
    ]
    false_healthy_top1 = (
        sum(1 for i in diseased_idx if "healthy" in y_pred[i].lower()) / len(diseased_idx)
        if diseased_idx else 0.0
    )
    false_healthy_gated = (
        sum(1 for i in diseased_idx if statuses[i] == "healthy") / len(diseased_idx)
        if diseased_idx else 0.0
    )

    # Unknown rejection rate
    unk_idx = [i for i, yt in enumerate(y_true) if yt == "unknown"]
    unk_rejected = (
        sum(1 for i in unk_idx if y_pred[i] == "unknown" or statuses[i] == "uncertain") / len(unk_idx)
        if unk_idx else None
    )

    prec, rec, f1_arr, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_sorted, zero_division=0
    )
    per_class = {
        lbl: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1_arr[i]), 4),
            "support": int(sup[i]),
        }
        for i, lbl in enumerate(labels_sorted)
        if sup[i] > 0
    }
    cm = confusion_matrix(y_true, y_pred, labels=labels_sorted).tolist()

    return {
        "num_samples": len(filtered),
        "overall_accuracy": round(overall_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "field_accuracy": round(field_acc, 4) if field_acc is not None else None,
        "lab_accuracy": round(lab_acc, 4) if lab_acc is not None else None,
        "diseased_as_healthy_top1_rate": round(false_healthy_top1, 4),
        "diseased_as_healthy_gated_rate": round(false_healthy_gated, 4),
        "unknown_rejection_rate": round(unk_rejected, 4) if unk_rejected is not None else None,
        "per_class": per_class,
        "confusion_labels": labels_sorted,
        "confusion_matrix": cm,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate AgriLLM vision model on frozen test")
    p.add_argument("--model", type=str, default="checkpoints/candidates/vision_v3/vision_classifier.onnx")
    p.add_argument("--classes", type=str, default="checkpoints/candidates/vision_v3/vision_classifier_classes.json")
    p.add_argument("--frozen_test", type=str, default="data/vision_frozen_test")
    p.add_argument("--full_test", type=str, default="data/vision_dataset_v3/test")
    p.add_argument("--manifest", type=str, default="data/vision_dataset_v3/manifest.csv")
    p.add_argument("--old_model", type=str, default="checkpoints/vision_backup_20261218/vision_classifier.onnx")
    p.add_argument("--old_classes", type=str, default="checkpoints/vision_backup_20261218/vision_classifier_classes.json")
    p.add_argument("--out_json", type=str, default="checkpoints/candidates/vision_v3/eval_report.json")
    args = p.parse_args()

    frozen_samples = collect_test_samples(Path(args.frozen_test)) if Path(args.frozen_test).exists() else []
    full_samples = (
        collect_test_samples(Path(args.full_test), Path(args.manifest))
        if Path(args.full_test).exists() else []
    )

    report: dict[str, Any] = {}

    if Path(args.model).exists():
        cand = VisionClassifier.load_if_exists(args.model, args.classes)
        assert cand is not None, f"Failed to load candidate model from {args.model}"
        if frozen_samples:
            report["candidate_frozen_field_test"] = evaluate_classifier(cand, frozen_samples)
        if full_samples:
            report["candidate_full_test"] = evaluate_classifier(cand, full_samples)
    else:
        print(f"[INFO] Candidate model not found yet at {args.model} (skipping candidate eval).", flush=True)

    if Path(args.old_model).exists() and frozen_samples:
        old_clf = VisionClassifier.load_if_exists(args.old_model, args.old_classes)
        if old_clf is not None:
            overlap = set(OLD_TO_V3_EQUIVALENT.values())
            report["old_model_frozen_overlap"] = evaluate_classifier(
                old_clf,
                frozen_samples,
                label_remap=OLD_TO_V3_EQUIVALENT,
                allowed_true_classes=overlap,
            )
            report["old_model_frozen_all"] = evaluate_classifier(
                old_clf,
                frozen_samples,
                label_remap=OLD_TO_V3_EQUIVALENT,
            )

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved evaluation report to {out_path}", flush=True)
    for k, v in report.items():
        if isinstance(v, dict) and "num_samples" in v:
            print(
                f"  [{k}] n={v['num_samples']} | acc={v.get('overall_accuracy')} | "
                f"macro_f1={v.get('macro_f1')} | field_acc={v.get('field_accuracy')} | "
                f"lab_acc={v.get('lab_accuracy')} | false_healthy_gated={v.get('diseased_as_healthy_gated_rate')} | "
                f"unk_reject={v.get('unknown_rejection_rate')}",
                flush=True,
            )


if __name__ == "__main__":
    main()
