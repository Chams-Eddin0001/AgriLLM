#!/usr/bin/env python3
"""
One-command promote or rollback script for AgriLLM vision classifier candidates.

Usage:
  Promote v3 candidate after inspecting eval_report.json:
    .venv/bin/python scripts/promote_vision_candidate.py --candidate checkpoints/candidates/vision_v3 --version vision_v3

  Roll back to backup or registry version:
    .venv/bin/python scripts/promote_vision_candidate.py --rollback checkpoints/vision_backup_20261218
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path


def backup_active(active_dir: Path) -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    bak_dir = active_dir / f"vision_backup_{stamp}"
    bak_dir.mkdir(parents=True, exist_ok=True)
    for name in (
        "vision_classifier.onnx",
        "vision_classifier.onnx.data",
        "vision_classifier.pt",
        "vision_classifier_classes.json",
        "vision_classifier_metrics.json",
    ):
        src = active_dir / name
        if src.exists():
            shutil.copy2(src, bak_dir / name)
    return bak_dir


def promote(candidate_dir: Path, active_dir: Path, version: str) -> None:
    req_onnx = candidate_dir / "vision_classifier.onnx"
    req_json = candidate_dir / "vision_classifier_classes.json"
    if not req_onnx.exists() or not req_json.exists():
        raise FileNotFoundError(f"Missing vision_classifier.onnx or classes JSON in {candidate_dir}")

    bak_dir = backup_active(active_dir)
    print(f"Backed up previous active model to {bak_dir}")

    # Remove old split .onnx.data if candidate is single-file
    old_data = active_dir / "vision_classifier.onnx.data"
    if old_data.exists() and not (candidate_dir / "vision_classifier.onnx.data").exists():
        old_data.unlink()

    for name in (
        "vision_classifier.onnx",
        "vision_classifier.onnx.data",
        "vision_classifier.pt",
        "vision_classifier_classes.json",
    ):
        src = candidate_dir / name
        if src.exists():
            shutil.copy2(src, active_dir / name)

    eval_rep = candidate_dir / "eval_report.json"
    if eval_rep.exists():
        shutil.copy2(eval_rep, active_dir / "vision_classifier_metrics.json")

    reg_dir = active_dir / "vision_registry"
    reg_dir.mkdir(parents=True, exist_ok=True)
    ver_dir = reg_dir / version
    ver_dir.mkdir(parents=True, exist_ok=True)
    for name in ("vision_classifier.onnx", "vision_classifier.pt", "vision_classifier_classes.json"):
        src = candidate_dir / name
        if src.exists():
            shutil.copy2(src, ver_dir / name)
    if eval_rep.exists():
        shutil.copy2(eval_rep, ver_dir / "metrics.json")

    manifest_path = reg_dir / "registry.json"
    registry = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"active": None, "versions": {}}
    registry["active"] = version
    registry["versions"][version] = {
        "promoted_at": datetime.now(timezone.utc).isoformat(),
        "promoted": True,
        "source": str(candidate_dir),
    }
    manifest_path.write_text(json.dumps(registry, indent=2), encoding="utf-8")
    print(f"Promoted {version} to {active_dir}!")


def rollback(backup_dir: Path, active_dir: Path) -> None:
    if not (backup_dir / "vision_classifier.onnx").exists():
        raise FileNotFoundError(f"Backup directory missing vision_classifier.onnx: {backup_dir}")
    for name in (
        "vision_classifier.onnx",
        "vision_classifier.onnx.data",
        "vision_classifier.pt",
        "vision_classifier_classes.json",
        "vision_classifier_metrics.json",
    ):
        src = backup_dir / name
        if src.exists():
            shutil.copy2(src, active_dir / name)
    print(f"Rolled back active model from {backup_dir} -> {active_dir}")


def main() -> None:
    p = argparse.ArgumentParser(description="Promote or rollback AgriLLM vision classifier")
    p.add_argument("--candidate", type=str, default="checkpoints/candidates/vision_v3")
    p.add_argument("--active_dir", type=str, default="checkpoints")
    p.add_argument("--version", type=str, default="vision_v3")
    p.add_argument("--rollback", type=str, default=None, help="Path to backup directory to restore")
    args = p.parse_args()

    if args.rollback:
        rollback(Path(args.rollback), Path(args.active_dir))
    else:
        promote(Path(args.candidate), Path(args.active_dir), args.version)


if __name__ == "__main__":
    main()
