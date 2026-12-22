#!/usr/bin/env python3
"""
Phase 5: Continuous improvement retraining pipeline for AgriLLM Vision Classifier.

Steps:
  1. Export ONLY verified, consented user submissions with an explicit verified `user_label`
     (via `export_vision_dataset.py`).
  2. Merge base `data/vision_dataset_v3/` (train/val) + verified user submissions into a
     retrain workspace (keeping `data/vision_frozen_test/` strictly untouched).
  3. Register the current active model (`checkpoints/vision_classifier.onnx`) as the
     baseline champion in `checkpoints/vision_registry/` FIRST by evaluating it on
     `data/vision_frozen_test/` (NEVER auto-promote when there is no baseline).
  4. Train candidate model into `checkpoints/candidates/<version>/`.
  5. Evaluate candidate on `data/vision_frozen_test/` and promote ONLY if it beats
     the baseline on frozen field macro-F1 and healthy-miss rate.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from scripts.export_vision_dataset import export_verified_dataset
from scripts.vision_registry import register_and_maybe_promote, register_baseline


def merge_base_and_submissions(
    base_dir: Path,
    submissions_dir: Path,
    merged_dir: Path,
) -> int:
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    shutil.copytree(base_dir, merged_dir)

    manifest_rows = []
    manifest_path = merged_dir / "manifest.csv"
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            manifest_rows = list(csv.DictReader(f))

    added = 0
    if submissions_dir.exists():
        for cls_dir in sorted(submissions_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            cls_name = cls_dir.name
            target_train = merged_dir / "train" / cls_name
            if not target_train.exists():
                # Only add submissions for known model classes
                continue
            for img in sorted(cls_dir.iterdir()):
                if img.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                    continue
                dest = target_train / f"user_{img.name}"
                shutil.copy2(img, dest)
                manifest_rows.append({
                    "rel_path": f"train/{cls_name}/{dest.name}",
                    "split": "train",
                    "class": cls_name,
                    "domain": "field",
                    "source_dataset": "user_verified_opt_in",
                    "source_folder": cls_name,
                    "group_id": f"user:{img.stem}",
                    "sha1": "",
                    "dhash": "",
                })
                added += 1

    if manifest_rows:
        fieldnames = list(manifest_rows[0].keys())
        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(manifest_rows)
    return added


def ensure_baseline_registered(
    active_dir: Path,
    frozen_test_dir: Path,
    registry_dir: Path,
) -> bool:
    manifest_path = registry_dir / "registry.json"
    if manifest_path.exists():
        reg = json.loads(manifest_path.read_text(encoding="utf-8"))
        if reg.get("active"):
            return True

    active_onnx = active_dir / "vision_classifier.onnx"
    active_classes = active_dir / "vision_classifier_classes.json"
    if not active_onnx.exists() or not active_classes.exists():
        print("[ERR] No active baseline model found in checkpoints/ to register as baseline champion.")
        return False

    base_eval_json = registry_dir / "baseline_eval.json"
    base_eval_json.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "scripts/eval_vision.py",
            "--model", str(active_onnx),
            "--classes", str(active_classes),
            "--frozen_test", str(frozen_test_dir),
            "--full_test", "",
            "--out_json", str(base_eval_json),
        ],
        check=True,
    )
    rep = json.loads(base_eval_json.read_text(encoding="utf-8"))
    metrics = rep.get("candidate_frozen_field_test")
    if not metrics or metrics.get("num_samples", 0) == 0:
        print("[ERR] Frozen field test evaluation produced no metrics; cannot register baseline.")
        return False

    register_baseline("baseline_champion", active_onnx, active_classes, metrics, registry_dir=registry_dir, active_dir=active_dir)
    print(f"Registered baseline_champion (frozen field macro-F1={metrics.get('macro_f1')}).")
    return True


def main() -> None:
    p = argparse.ArgumentParser(description="Retrain AgriLLM vision classifier with base v3 + verified user photos")
    p.add_argument("--version", required=True, help="Candidate version tag (e.g. v3_1)")
    p.add_argument("--base_dir", default="data/vision_dataset_v3")
    p.add_argument("--frozen_test", default="data/vision_frozen_test")
    p.add_argument("--model_name", default="mobilenet_v3_large", choices=["mobilenet_v3_large", "convnext_tiny"])
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--dry_run_export_only", action="store_true")
    args = p.parse_args()

    # 1. Export verified user submissions
    sub_manifest = export_verified_dataset(args.version, out_dir="data/vision_datasets")
    print(f"Exported verified user submissions: {sub_manifest['total_exported']} samples")
    if args.dry_run_export_only:
        return

    # 2. Ensure baseline champion is registered first (never auto-promote with no baseline)
    active_dir = Path("checkpoints")
    registry_dir = active_dir / "vision_registry"
    if not ensure_baseline_registered(active_dir, Path(args.frozen_test), registry_dir):
        raise SystemExit("Baseline registration failed; aborting retrain promotion.")

    # 3. Merge base dataset v3 + verified submissions
    merged_dir = Path(f"data/vision_retrain_{args.version}")
    added = merge_base_and_submissions(Path(args.base_dir), Path("data/vision_datasets") / args.version, merged_dir)
    print(f"Merged dataset at {merged_dir} (+{added} verified user samples)")

    # 4. Train candidate
    cand_dir = Path("checkpoints/candidates") / args.version
    subprocess.run(
        [
            sys.executable,
            "scripts/train_vision_classifier.py",
            "--data_dir", str(merged_dir),
            "--output_dir", str(cand_dir),
            "--model_name", args.model_name,
            "--epochs", str(args.epochs),
            "--batch_size", str(args.batch_size),
        ],
        check=True,
    )

    # 5. Evaluate candidate on frozen field test
    eval_json = cand_dir / "eval_report.json"
    subprocess.run(
        [
            sys.executable,
            "scripts/eval_vision.py",
            "--model", str(cand_dir / "vision_classifier.onnx"),
            "--classes", str(cand_dir / "vision_classifier_classes.json"),
            "--frozen_test", args.frozen_test,
            "--out_json", str(eval_json),
        ],
        check=True,
    )
    rep = json.loads(eval_json.read_text(encoding="utf-8"))
    cand_metrics = rep["candidate_frozen_field_test"]

    # 6. Gate promotion on frozen field macro-F1 + healthy-miss rate
    promoted, reason = register_and_maybe_promote(
        args.version,
        cand_dir / "vision_classifier.onnx",
        cand_dir / "vision_classifier_classes.json",
        cand_metrics,
        registry_dir=registry_dir,
        active_dir=active_dir,
    )
    print(f"Promotion gate ({args.version}): promoted={promoted} | {reason}")


if __name__ == "__main__":
    main()
