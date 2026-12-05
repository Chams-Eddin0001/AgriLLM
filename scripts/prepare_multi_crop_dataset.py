#!/usr/bin/env python3
"""
Multi-Crop Dataset Aggregator and Normalizer for AgriLLM Vision Classifier.

Maps diverse open-source plant pathology datasets into the unified 86-disease
taxonomy defined in `agrillm.inference.disease_catalog.CROP_DISEASES`.

Datasets mapped:
  1. PlantVillage (Tomato, Potato, Pepper, Apple, Peach, Grape, Orange, Corn, etc.)
  2. Olive Tree Disease & Pest Dataset (Olive Knot, Peacock Spot, Verticillium, Healthy)
  3. Wheat & Barley Disease Dataset (Yellow Rust, Leaf Rust, Septoria, Smut)
  4. Date Palm & Citrus Disease Datasets
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from agrillm.inference.disease_catalog import CROP_DISEASES

# Mapping from common dataset folder names to our canonical class IDs
DATASET_CLASS_MAPPING = {
    # PlantVillage Tomato
    "Tomato___Bacterial_spot": "tomato_bacterial_spot",
    "Tomato___Early_blight": "tomato_early_blight",
    "Tomato___Late_blight": "tomato_late_blight",
    "Tomato___Septoria_leaf_spot": "tomato_septoria",
    "Tomato___Spider_mites Two-spotted_spider_mite": "tomato_spider_mites",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "tomato_tylcv",
    "Tomato___healthy": "tomato_healthy",
    # PlantVillage Potato
    "Potato___Early_blight": "potato_early_blight",
    "Potato___Late_blight": "potato_late_blight",
    "Potato___healthy": "potato_healthy",
    # PlantVillage Pepper
    "Pepper__bell___Bacterial_spot": "pepper_bacterial_spot",
    "Pepper__bell___healthy": "pepper_healthy",
    # PlantVillage Apple
    "Apple___Apple_scab": "apple_scab",
    "Apple___Black_rot": "apple_fire_blight",
    "Apple___Cedar_apple_rust": "apple_powdery_mildew",
    "Apple___healthy": "apple_healthy",
    # PlantVillage Peach
    "Peach___Bacterial_spot": "peach_shot_hole",
    "Peach___healthy": "peach_healthy",
    # PlantVillage Grape
    "Grape___Black_rot": "grape_black_rot",
    "Grape___Esca_(Black_Measles)": "grape_esca",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": "grape_downy_mildew",
    "Grape___healthy": "grape_healthy",
    # PlantVillage Citrus / Orange
    "Citrus___Black_spot": "citrus_black_spot",
    "Citrus___Canker": "citrus_canker",
    "Citrus___Greening": "citrus_tristeza_chlorosis",
    "Citrus___healthy": "citrus_healthy",
    # Olive Tree Diseases
    "olive_knot": "olive_knot",
    "tuberculosis": "olive_knot",
    "peacock_spot": "olive_peacock_spot",
    "oeil_de_paon": "olive_peacock_spot",
    "olive_healthy": "olive_healthy",
    "verticillium": "olive_verticillium_wilt",
    # Wheat
    "stripe_rust": "wheat_yellow_rust",
    "yellow_rust": "wheat_yellow_rust",
    "leaf_rust": "wheat_leaf_rust",
    "brown_rust": "wheat_leaf_rust",
    "septoria": "wheat_septoria",
    "loose_smut": "wheat_smut",
    "wheat_healthy": "wheat_healthy",
}


def build_canonical_taxonomy_manifest() -> dict[str, Any]:
    """Generates the full master taxonomy with crop-to-disease mappings."""
    all_classes = []
    crop_map = {}
    for crop_key, diseases in CROP_DISEASES.items():
        # Add healthy class for every crop
        healthy_id = f"{crop_key}_healthy"
        all_classes.append(healthy_id)
        crop_map[healthy_id] = crop_key
        for d in diseases:
            did = d[0]
            all_classes.append(did)
            crop_map[did] = crop_key

    return {
        "total_crops": len(CROP_DISEASES),
        "total_classes": len(all_classes),
        "classes": sorted(list(set(all_classes))),
        "crop_map": crop_map,
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare canonical multi-crop plant disease dataset")
    parser.add_argument("--source_dir", type=str, help="Directory containing raw downloaded datasets")
    parser.add_argument("--output_dir", type=str, default="data/plant_images", help="Destination normalized directory")
    parser.add_argument("--export_manifest_only", action="store_true", help="Export taxonomy manifest JSON only")
    args = parser.parse_args()

    manifest = build_canonical_taxonomy_manifest()
    manifest_path = Path("checkpoints/vision_classifier_classes.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"✅ Generated master taxonomy manifest ({manifest['total_classes']} classes across {manifest['total_crops']} crops) at {manifest_path}")

    if args.export_manifest_only or not args.source_dir:
        return

    src = Path(args.source_dir)
    dst = Path(args.output_dir)
    dst.mkdir(parents=True, exist_ok=True)

    copied = 0
    for root, dirs, files in os.walk(src):
        folder_name = os.path.basename(root)
        if folder_name in DATASET_CLASS_MAPPING:
            target_class = DATASET_CLASS_MAPPING[folder_name]
            target_dir = dst / target_class
            target_dir.mkdir(parents=True, exist_ok=True)
            for f in files:
                if f.lower().endswith((".jpg", ".jpeg", ".png", ".webp")):
                    shutil.copy2(os.path.join(root, f), target_dir / f)
                    copied += 1

    print(f"🎉 Successfully normalized and organized {copied} plant pathology images into {dst}")


if __name__ == "__main__":
    main()
