#!/usr/bin/env python3
"""
Phase 0: Fast inventory of all datasets in `new files/`, checking image counts,
resolutions, corrupt files, SHA1 exact duplicates, and 64-bit dHash near-duplicates.
Writes docs/VISION_DATA_INVENTORY.md and data/processed/vision_inventory.json.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
NEW_FILES = Path("new files")

FULL_SCAN_ROOTS = [
    ("archive(13)", "PlantDoc (archive 13 flat)", "field"),
    ("archive(14)", "PlantDoc (archive 14 train/test)", "field"),
    ("archive(3)", "Olive (archive 3 Roboflow)", "field"),
    ("dataset", "Olive (dataset train/test)", "field"),
    ("archive(8)/CitrusLeafPathology-14/CitrusLeafPathology-14", "Citrus (CitrusLeafPathology-14)", "field"),
    ("Citrus Leaf Disease Image", "Citrus (Citrus Leaf Disease Image)", "field"),
    ("train", "Citrus (archive 5 orange leaf sets)", "field_augmented_mix"),
    ("Wheat Disease Dataset", "Wheat Disease Dataset", "field"),
    ("archive(11)/Date Palm data", "Date Palm (archive 11)", "field"),
    ("palm/Palm Leaves Dataset", "Date Palm (Palm Leaves Dataset)", "field"),
    ("PlantVillage-Dataset-master/raw/color", "PlantVillage (raw/color)", "lab"),
    ("PlantVillage-Dataset-master/raw/segmented", "PlantVillage (raw/segmented)", "lab"),
    ("banana leaf disease dataset", "Banana (Out of Scope)", "out_of_scope"),
    ("EggplantLeaf-ImageDataset", "Eggplant (Out of Scope)", "out_of_scope"),
]

EXCLUDED_ROOTS = [
    ("archive(1)", "New Plant Diseases Dataset (Augmented PlantVillage)", "excluded_augmented"),
    ("plant-diseases-dataset", "Plant Diseases Dataset (Augmented/Dup PlantVillage)", "excluded_augmented"),
    ("Apple_Disease_Dataset", "Apple Disease Dataset (Augmented)", "excluded_augmented"),
    ("archive(8)/CitrusLeafPathology-14-Aug", "CitrusLeafPathology-14-Aug (Augmented)", "excluded_augmented"),
    ("archive(11)/date palm data", "archive(11) nested duplicate of Date Palm data", "excluded_duplicate"),
]


def compute_dhash(img: Image.Image, hash_size: int = 8) -> str:
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = list(gray.get_flattened_data()) if hasattr(gray, "get_flattened_data") else list(gray.getdata())
    bits = 0
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            bits = (bits << 1) | (1 if pixels[row_start + col] > pixels[row_start + col + 1] else 0)
    return f"{bits:016x}"


def inspect_image(args: tuple[str, str, str]) -> dict[str, Any]:
    path_str, dataset_name, class_name = args
    p = Path(path_str)
    try:
        h_sha1 = hashlib.sha1()
        with open(p, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                h_sha1.update(chunk)
        sha1 = h_sha1.hexdigest()

        with Image.open(p) as im:
            orig_w, orig_h = im.size
            exif = im.getexif()
            orient = exif.get(274, 1) if exif else 1
            w, h = (orig_h, orig_w) if orient in (5, 6, 7, 8) else (orig_w, orig_h)
            if im.format == "JPEG":
                im.draft("L", (64, 64))
            im.load()
            dhash = compute_dhash(im)

        return {
            "path": path_str,
            "dataset": dataset_name,
            "class": class_name,
            "ok": True,
            "w": w,
            "h": h,
            "sha1": sha1,
            "dhash": dhash,
        }
    except Exception as e:
        return {
            "path": path_str,
            "dataset": dataset_name,
            "class": class_name,
            "ok": False,
            "error": str(e),
        }


def collect_images(root: Path) -> list[tuple[str, str]]:
    items = []
    for dirpath, _, filenames in os.walk(root):
        dp = Path(dirpath)
        rel = dp.relative_to(root)
        cls = dp.name if str(rel) != "." else "_root"
        for fn in filenames:
            if Path(fn).suffix.lower() in IMAGE_EXTS:
                items.append((str(dp / fn), cls))
    return items


def count_images_fast(root: Path) -> int:
    if not root.exists():
        return 0
    cnt = 0
    for _, _, filenames in os.walk(root):
        for fn in filenames:
            if Path(fn).suffix.lower() in IMAGE_EXTS:
                cnt += 1
    return cnt


def main() -> None:
    t0 = time.time()
    tasks: list[tuple[str, str, str]] = []
    dataset_meta: dict[str, dict[str, Any]] = {}

    for rel_path, label, role in FULL_SCAN_ROOTS:
        root = NEW_FILES / rel_path
        if not root.exists():
            print(f"[WARN] Missing: {root}", flush=True)
            continue
        imgs = collect_images(root)
        dataset_meta[label] = {"rel_path": rel_path, "role": role, "raw_count": len(imgs)}
        for p, cls in imgs:
            tasks.append((p, label, cls))

    print(f"Scanning {len(tasks)} images across {len(dataset_meta)} datasets...", flush=True)
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        for i, res in enumerate(ex.map(inspect_image, tasks, chunksize=100), 1):
            results.append(res)
            if i % 5000 == 0 or i == len(tasks):
                print(f"  Progress: {i}/{len(tasks)} ({time.time() - t0:.1f}s)", flush=True)

    per_ds_class: dict[str, dict[str, dict[str, Any]]] = defaultdict(lambda: defaultdict(lambda: {
        "count": 0, "corrupt": 0, "min_w": 10**9, "max_w": 0, "min_h": 10**9, "max_h": 0,
        "sha1s": set(), "dhashes": set(), "corrupt_files": []
    }))

    global_sha1: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    global_dhash: dict[str, list[tuple[str, str, str]]] = defaultdict(list)

    for r in results:
        ds = r["dataset"]
        cls = r["class"]
        st = per_ds_class[ds][cls]
        st["count"] += 1
        if not r["ok"]:
            st["corrupt"] += 1
            st["corrupt_files"].append(r["path"])
        else:
            st["min_w"] = min(st["min_w"], r["w"])
            st["max_w"] = max(st["max_w"], r["w"])
            st["min_h"] = min(st["min_h"], r["h"])
            st["max_h"] = max(st["max_h"], r["h"])
            st["sha1s"].add(r["sha1"])
            st["dhashes"].add(r["dhash"])
            global_sha1[r["sha1"]].append((ds, cls, r["path"]))
            global_dhash[r["dhash"]].append((ds, cls, r["path"]))

    cross_sha1_pairs: dict[tuple[str, str], int] = defaultdict(int)
    within_sha1_dups: dict[str, int] = defaultdict(int)
    for sha1, occ in global_sha1.items():
        if len(occ) > 1:
            dss = sorted({o[0] for o in occ})
            if len(dss) == 1:
                within_sha1_dups[dss[0]] += len(occ) - 1
            else:
                for i in range(len(dss)):
                    for j in range(i + 1, len(dss)):
                        cross_sha1_pairs[(dss[i], dss[j])] += 1

    cross_dhash_pairs: dict[tuple[str, str], int] = defaultdict(int)
    within_dhash_dups: dict[str, int] = defaultdict(int)
    for dh, occ in global_dhash.items():
        if len(occ) > 1:
            dss = sorted({o[0] for o in occ})
            if len(dss) == 1:
                within_dhash_dups[dss[0]] += len(occ) - 1
            else:
                for i in range(len(dss)):
                    for j in range(i + 1, len(dss)):
                        cross_dhash_pairs[(dss[i], dss[j])] += 1

    import torch
    gpu_info = f"torch={torch.__version__}, cuda_available={torch.cuda.is_available()}"

    lines = [
        "# Vision Data Inventory (Phase 0)",
        "",
        f"- **GPU / CUDA check**: `{gpu_info}`. Host has NVIDIA GeForce MX450 (2 GB VRAM, driver 550.163.01), while `.venv` has CPU-only PyTorch (`2.15.0+cpu`). Because 2 GB VRAM + CPU-only PyTorch is insufficient for full multi-class training, training is prepared for **Google Colab (T4/A100 GPU)**.",
        "- **Zip archives**: All 16 `.zip` files in `new files/` are already extracted into matching directories (plus `archive(5).zip` -> `train/`, `archive(4).zip` -> `Wheat Disease Dataset/`, `archive(2).zip` -> `dataset/`, `archive(10).zip` -> `Citrus Leaf Disease Image/`, `archive(12).zip` -> `palm/`, `archive(7).zip` -> `banana leaf disease dataset/`, `archive(6).zip` -> `plant-diseases-dataset/`, `archive(9).zip` -> `Apple_Disease_Dataset/`).",
        "",
        "## Excluded Datasets (Augmented / Duplicate Lab Data)",
        "",
        "| Folder | Description | Status | Image Count |",
        "|---|---|---|---|",
    ]
    for rel_path, label, role in EXCLUDED_ROOTS:
        cnt = count_images_fast(NEW_FILES / rel_path)
        lines.append(f"| `{rel_path}` | {label} | EXCLUDED | {cnt:,} |")

    lines.extend([
        "",
        "## Scanned Datasets Summary",
        "",
        "| Dataset | Folder | Role | Total Files | Corrupt | Unique SHA1 | Within-Dataset SHA1 Dups | Within-Dataset dHash Dups |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ])
    for ds_label, meta in dataset_meta.items():
        classes = per_ds_class[ds_label]
        total = sum(c["count"] for c in classes.values())
        corrupt = sum(c["corrupt"] for c in classes.values())
        all_sha1 = set()
        for c in classes.values():
            all_sha1.update(c["sha1s"])
        dups = within_sha1_dups.get(ds_label, 0)
        dh_dups = within_dhash_dups.get(ds_label, 0)
        lines.append(f"| {ds_label} | `{meta['rel_path']}` | {meta['role']} | {total:,} | {corrupt} | {len(all_sha1):,} | {dups:,} | {dh_dups:,} |")

    lines.extend([
        "",
        "## Cross-Dataset Overlap (Exact SHA1 & Perceptual dHash)",
        "",
        "| Dataset A | Dataset B | Shared Exact SHA1s | Shared dHash Buckets |",
        "|---|---|---:|---:|",
    ])
    all_pairs = sorted(set(cross_sha1_pairs.keys()) | set(cross_dhash_pairs.keys()))
    for a, b in all_pairs:
        lines.append(f"| {a} | {b} | {cross_sha1_pairs.get((a, b), 0):,} | {cross_dhash_pairs.get((a, b), 0):,} |")

    lines.extend([
        "",
        "## Per-Dataset & Per-Class Breakdown",
        "",
    ])
    for ds_label, meta in dataset_meta.items():
        lines.append(f"### {ds_label} (`{meta['rel_path']}` — {meta['role']})")
        lines.append("")
        lines.append("| Class Folder | Images | Corrupt | Min WxH | Max WxH | Unique SHA1 | Unique dHash |")
        lines.append("|---|---:|---:|---|---|---:|---:|")
        for cls in sorted(per_ds_class[ds_label].keys()):
            st = per_ds_class[ds_label][cls]
            ok_cnt = st["count"] - st["corrupt"]
            min_wh = f"{st['min_w']}x{st['min_h']}" if ok_cnt > 0 else "-"
            max_wh = f"{st['max_w']}x{st['max_h']}" if ok_cnt > 0 else "-"
            lines.append(f"| `{cls}` | {st['count']:,} | {st['corrupt']} | {min_wh} | {max_wh} | {len(st['sha1s']):,} | {len(st['dhashes']):,} |")
        lines.append("")

    corrupt_all = [r["path"] for r in results if not r["ok"]]
    lines.append("## Corrupt / Unreadable Files")
    lines.append("")
    if corrupt_all:
        for cp in corrupt_all[:100]:
            lines.append(f"- `{cp}`")
        if len(corrupt_all) > 100:
            lines.append(f"- ... and {len(corrupt_all) - 100} more")
    else:
        lines.append("None detected.")

    out_md = Path("docs/VISION_DATA_INVENTORY.md")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Save per-image metadata cache for Phase 1 builder
    cache_path = Path("data/processed/vision_inventory.json")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump([r for r in results if r["ok"]], f)

    print(f"Wrote {out_md} and {cache_path} ({len(results)} images in {time.time() - t0:.1f}s, {len(corrupt_all)} corrupt).", flush=True)


if __name__ == "__main__":
    main()
