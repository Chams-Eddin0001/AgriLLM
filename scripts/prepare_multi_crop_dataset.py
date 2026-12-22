#!/usr/bin/env python3
"""
Multi-Crop Dataset Aggregator and Normalizer for AgriLLM Vision Classifier.

Reads canonical mappings from `configs/vision_label_map.yaml` (never using the old
mis-mapped DATASET_CLASS_MAPPING) and writes candidate manifests to
`checkpoints/candidates/<version>/vision_classifier_classes.json` (NEVER overwriting
the active `checkpoints/vision_classifier_classes.json`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

import yaml

from agrillm.inference.disease_catalog import CROP_DISEASES

LABEL_MAP_YAML = Path("configs/vision_label_map.yaml")


def load_yaml_class_mapping(yaml_path: Path = LABEL_MAP_YAML) -> dict[str, str]:
    """Build flattened source_folder -> canonical_class mapping from vision_label_map.yaml."""
    if not yaml_path.exists():
        return {}
    cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    mapping: dict[str, str] = {}
    for ds in cfg.get("datasets", []):
        for src_folder, target in (ds.get("classes") or {}).items():
            if target and target != "EXCLUDE":
                mapping[src_folder] = target
    return mapping


DATASET_CLASS_MAPPING = load_yaml_class_mapping()


def build_canonical_taxonomy_manifest() -> dict[str, Any]:
    """Generates the master taxonomy manifest with crop-to-disease mappings."""
    all_classes = []
    crop_map = {}
    for crop_key, diseases in CROP_DISEASES.items():
        healthy_id = f"{crop_key}_healthy"
        all_classes.append(healthy_id)
        crop_map[healthy_id] = crop_key
        for d in diseases:
            did = d[0]
            all_classes.append(did)
            crop_map[did] = crop_key

    # Include yaml crop_map overrides (e.g. unknown, date_palm_*)
    if LABEL_MAP_YAML.exists():
        cfg = yaml.safe_load(LABEL_MAP_YAML.read_text(encoding="utf-8")) or {}
        for k, v in (cfg.get("crop_map") or {}).items():
            all_classes.append(k)
            crop_map[k] = v

    return {
        "total_crops": len(CROP_DISEASES),
        "total_classes": len(set(all_classes)),
        "classes": sorted(set(all_classes)),
        "crop_map": crop_map,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare canonical multi-crop plant disease dataset")
    parser.add_argument("--source_dir", type=str, help="Directory containing raw downloaded datasets")
    parser.add_argument("--output_dir", type=str, default="data/plant_images", help="Destination normalized directory")
    parser.add_argument("--version", type=str, default="v3_candidate", help="Candidate version folder under checkpoints/candidates/")
    parser.add_argument("--export_manifest_only", action="store_true", help="Export taxonomy manifest JSON only")
    args = parser.parse_args()

    manifest = build_canonical_taxonomy_manifest()
    manifest_path = Path("checkpoints/candidates") / args.version / "vision_classifier_classes.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"Generated candidate taxonomy manifest ({manifest['total_classes']} classes) at {manifest_path}")

    if args.export_manifest_only or not args.source_dir:
        return

    mapping = load_yaml_class_mapping()
    src = Path(args.source_dir)
    dst = Path(args.output_dir)
    dst.mkdir(parents=True, exist_ok=True)

    copied = 0
    for root, _, files in os.walk(src):
        folder_name = os.path.basename(root)
        if folder_name in mapping:
            target_class = mapping[folder_name]
            target_dir = dst / target_class
            target_dir.mkdir(parents=True, exist_ok=True)
            for f in files:
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    shutil.copy2(os.path.join(root, f), target_dir / f)
                    copied += 1

    print(f"Normalized and organized {copied} images into {dst}")


if __name__ == "__main__":
    main()
