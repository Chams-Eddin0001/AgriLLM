#!/usr/bin/env python3
"""
Phase 1: Build reproducible AgriLLM vision dataset v3 -> data/vision_dataset_v3/
and frozen field test -> data/vision_frozen_test/.

Reads configs/vision_label_map.yaml, deduplicates across datasets (SHA1 + dHash + Roboflow stem),
caps PlantVillage at 300/class (selecting whole leaf_grouping clusters), includes ALL field images
uncapped, resizes copies to max side 512px (EXIF-transposed RGB), and splits strictly by group
(leaf_grouping for PlantVillage; perceptual-hash clusters for all other datasets).

Never deletes or modifies anything in `new files/`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
NEW_FILES_DIR = Path("new files")
INVENTORY_CACHE = Path("data/processed/vision_inventory.json")
LABEL_MAP_PATH = Path("configs/vision_label_map.yaml")
OUT_V3 = Path("data/vision_dataset_v3")
OUT_FROZEN = Path("data/vision_frozen_test")
OUT_USER_PHOTOS = Path("data/vision_user_photos")

ROBOFLOW_RF_RE = re.compile(r"(_jpe?g|_png)?\.rf\.[0-9a-zA-Z]+$", re.IGNORECASE)


def compute_sha1_and_dhash(path: Path) -> tuple[str, str]:
    h_sha1 = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h_sha1.update(chunk)
    with Image.open(path) as im:
        if im.format == "JPEG":
            im.draft("L", (64, 64))
        im.load()
        gray = im.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        pixels = list(gray.get_flattened_data()) if hasattr(gray, "get_flattened_data") else list(gray.getdata())
        bits = 0
        for row in range(8):
            rs = row * 9
            for col in range(8):
                bits = (bits << 1) | (1 if pixels[rs + col] > pixels[rs + col + 1] else 0)
    return h_sha1.hexdigest(), f"{bits:016x}"


def load_inventory_lookup() -> dict[str, dict[str, Any]]:
    if not INVENTORY_CACHE.exists():
        return {}
    print(f"Loading cached hashes from {INVENTORY_CACHE}...", flush=True)
    with open(INVENTORY_CACHE, encoding="utf-8") as f:
        rows = json.load(f)
    return {r["path"]: r for r in rows}


def load_pv_leaf_map(rel_path: str) -> dict[str, str]:
    p = NEW_FILES_DIR / rel_path
    if not p.exists():
        return {}
    with open(p, encoding="utf-8") as f:
        raw = json.load(f)
    out: dict[str, str] = {}
    for k, vals in raw.items():
        if vals:
            out[k.lower().strip()] = str(vals[0])
    return out


def pv_leaf_group(stem: str, leaf_map: dict[str, str]) -> str | None:
    s = stem.lower().strip()
    cand = s.split("___", 1)[1].strip() if "___" in s else s
    for key in (cand, s, cand.replace("_tgs_", "_")):
        if key in leaf_map:
            return f"pvleaf:{leaf_map[key]}"
    return None


def cluster_dhash_groups(items: list[dict[str, Any]], max_hamming: int = 3) -> list[str]:
    """
    Union-find clustering on 64-bit dHash (Hamming distance <= max_hamming)
    within a single canonical class using fast vectorized uint64 XOR.
    For PlantVillage items with an explicit leaf_map ID, only exact/near-identical
    dHashes (<= 1) or explicit leaf IDs are merged so studio leaves don't chain.
    """
    n = len(items)
    if n == 0:
        return []
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_explicit: dict[str, int] = {}
    for i, it in enumerate(items):
        exp = it.get("explicit_group")
        if exp:
            if exp in by_explicit:
                union(i, by_explicit[exp])
            else:
                by_explicit[exp] = i

    hashes = np.array([int(it["dhash"], 16) for it in items], dtype=np.uint64)
    has_exp = np.array([bool(it.get("explicit_group")) for it in items], dtype=bool)
    lut = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint8)
    for i in range(n - 1):
        # Do not dHash-chain items that already have distinct explicit PlantVillage leaf IDs
        xor = hashes[i + 1:] ^ hashes[i]
        byte_view = xor.view(np.uint8).reshape(-1, 8)
        dists = lut[byte_view].sum(axis=1)
        thresh = 1 if has_exp[i] else max_hamming
        matches = np.where(dists <= thresh)[0]
        for offset in matches:
            j = i + 1 + int(offset)
            if has_exp[i] and has_exp[j] and items[i]["explicit_group"] != items[j]["explicit_group"]:
                continue
            union(i, j)

    return [f"{items[i]['canonical_class']}:grp_{find(i)}" for i in range(n)]


def export_resized_image(job: tuple[str, str, int]) -> tuple[str, bool, str]:
    src_str, dst_str, max_side = job
    try:
        dst = Path(dst_str)
        dst.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(src_str) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            if max(w, h) > max_side:
                im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            im.save(dst, format="JPEG", quality=92)
        return dst_str, True, ""
    except Exception as e:
        return dst_str, False, str(e)


def split_groups_by_domain(
    records: list[dict[str, Any]],
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """
    Split a class's records into train/val/test strictly by group_id (zero group leakage),
    stratified by group domain (`field` if group contains any field photo, else `lab`).
    """
    rng = random.Random(seed)
    splits: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}

    by_grp_all: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_grp_all[r["group_id"]].append(r)

    grp_by_dom: dict[str, list[str]] = {"field": [], "lab": []}
    for gid, grecs in sorted(by_grp_all.items()):
        dom = "field" if any(r["domain"] == "field" for r in grecs) else "lab"
        grp_by_dom[dom].append(gid)

    for dom in ("field", "lab"):
        grp_ids = grp_by_dom[dom]
        if not grp_ids:
            continue
        rng.shuffle(grp_ids)
        ng = len(grp_ids)

        if ng == 1:
            splits["train"].extend(by_grp_all[grp_ids[0]])
        elif ng == 2:
            splits["train"].extend(by_grp_all[grp_ids[0]])
            splits["test"].extend(by_grp_all[grp_ids[1]])
        else:
            n_test = max(1, round(0.15 * ng))
            n_val = max(1, round(0.15 * ng))
            if n_test + n_val >= ng:
                n_test = 1
                n_val = 1
            test_grps = grp_ids[:n_test]
            val_grps = grp_ids[n_test:n_test + n_val]
            train_grps = grp_ids[n_test + n_val:]
            for g in train_grps:
                splits["train"].extend(by_grp_all[g])
            for g in val_grps:
                splits["val"].extend(by_grp_all[g])
            for g in test_grps:
                splits["test"].extend(by_grp_all[g])

    return splits


def main() -> None:
    t0 = time.time()
    cfg = yaml.safe_load(LABEL_MAP_PATH.read_text(encoding="utf-8"))
    max_side = int(cfg.get("target_max_side", 512))
    inv_lookup = load_inventory_lookup()

    # Clean previous build outputs if re-running
    for d in (OUT_V3, OUT_FROZEN):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    # 1. Collect candidate records in dataset priority order
    candidates_by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_sha1: set[str] = set()
    seen_rf_stems: set[tuple[str, str]] = set()
    stats_dedup = Counter()

    datasets_cfg = sorted(cfg["datasets"], key=lambda d: int(d.get("priority", 99)))
    for ds in datasets_cfg:
        ds_name = ds["name"]
        root = Path(ds["root"]) if ds.get("absolute_to_repo") else (NEW_FILES_DIR / ds["root"])
        if not root.exists():
            print(f"[WARN] Missing dataset root: {root}", flush=True)
            continue

        domain = ds["domain"]
        class_map: dict[str, str] = ds["classes"]
        strip_rf = bool(ds.get("strip_roboflow_suffix", False))
        prefixes = tuple(ds.get("include_only_prefixes") or [])
        cap = ds.get("cap_per_class")
        leaf_map = load_pv_leaf_map(ds["leaf_map"]) if ds.get("leaf_map") else {}

        per_ds_class_items: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for dirpath, _, filenames in os.walk(root):
            dp = Path(dirpath)
            folder = dp.name
            if folder not in class_map:
                continue
            target = class_map[folder]
            if target == "EXCLUDE":
                stats_dedup["excluded_by_map"] += len(filenames)
                continue

            for fn in sorted(filenames):
                if Path(fn).suffix.lower() not in IMAGE_EXTS:
                    continue
                if prefixes and not fn.startswith(prefixes):
                    stats_dedup["excluded_aug_prefix"] += 1
                    continue

                fpath = dp / fn
                fpath_str = str(fpath)

                if strip_rf:
                    base_stem = ROBOFLOW_RF_RE.sub("", fpath.stem)
                    rf_key = (target, base_stem.lower())
                    if rf_key in seen_rf_stems:
                        stats_dedup["dedup_roboflow_aug"] += 1
                        continue
                    seen_rf_stems.add(rf_key)
                    explicit_group = f"rf:{target}:{base_stem.lower()}"
                elif leaf_map:
                    explicit_group = pv_leaf_group(fpath.stem, leaf_map)
                else:
                    explicit_group = None

                cached = inv_lookup.get(fpath_str)
                if cached:
                    sha1 = cached["sha1"]
                    dhash = cached["dhash"]
                else:
                    try:
                        sha1, dhash = compute_sha1_and_dhash(fpath)
                    except Exception:
                        stats_dedup["corrupt_skipped"] += 1
                        continue

                if sha1 in seen_sha1:
                    stats_dedup["dedup_sha1"] += 1
                    continue
                seen_sha1.add(sha1)

                per_ds_class_items[target].append({
                    "src_path": fpath_str,
                    "source_dataset": ds_name,
                    "source_folder": folder,
                    "canonical_class": target,
                    "domain": domain,
                    "sha1": sha1,
                    "dhash": dhash,
                    "explicit_group": explicit_group,
                })

        # Apply PlantVillage cap per class selecting whole leaf groups
        for target, items in per_ds_class_items.items():
            if cap and len(items) > int(cap):
                # Group items first so we select whole leaves up to `cap`
                grp_labels = cluster_dhash_groups(items, max_hamming=3)
                by_g: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for it, g in zip(items, grp_labels):
                    by_g[g].append(it)
                g_keys = sorted(by_g.keys())
                random.Random(42).shuffle(g_keys)
                kept: list[dict[str, Any]] = []
                for g in g_keys:
                    if len(kept) >= int(cap):
                        break
                    kept.extend(by_g[g])
                stats_dedup["pv_capped_out"] += len(items) - len(kept)
                items = kept
            candidates_by_class[target].extend(items)

    # 2. Within each canonical class, collapse exact/near-dup dHash (Hamming <= 2 across datasets)
    # and assign group_ids for Hamming <= 3
    final_by_class: dict[str, list[dict[str, Any]]] = {}
    for cls, items in sorted(candidates_by_class.items()):
        # Collapse exact dhash duplicates (keeping higher-priority earlier dataset)
        deduped_items: list[dict[str, Any]] = []
        seen_dh: set[str] = set()
        for it in items:
            if it["dhash"] in seen_dh:
                stats_dedup["dedup_exact_dhash"] += 1
                continue
            seen_dh.add(it["dhash"])
            deduped_items.append(it)

        grp_ids = cluster_dhash_groups(deduped_items, max_hamming=3)
        for it, gid in zip(deduped_items, grp_ids):
            it["group_id"] = gid
        final_by_class[cls] = deduped_items

    # 3. Group-aware train/val/test split + build copy/resize jobs
    jobs: list[tuple[str, str, int]] = []
    manifest_rows: list[dict[str, Any]] = []
    frozen_rows: list[dict[str, Any]] = []

    for cls, items in sorted(final_by_class.items()):
        splits = split_groups_by_domain(items, seed=42)
        for split_name, recs in splits.items():
            for idx, r in enumerate(recs):
                out_name = f"{r['source_dataset']}_{idx:05d}_{r['sha1'][:8]}.jpg"
                dst_v3 = OUT_V3 / split_name / cls / out_name
                jobs.append((r["src_path"], str(dst_v3), max_side))
                row = {
                    "rel_path": f"{split_name}/{cls}/{out_name}",
                    "split": split_name,
                    "class": cls,
                    "domain": r["domain"],
                    "source_dataset": r["source_dataset"],
                    "source_folder": r["source_folder"],
                    "group_id": r["group_id"],
                    "sha1": r["sha1"],
                    "dhash": r["dhash"],
                }
                manifest_rows.append(row)
                if split_name == "test" and r["domain"] == "field":
                    dst_frozen = OUT_FROZEN / cls / out_name
                    jobs.append((r["src_path"], str(dst_frozen), max_side))
                    frozen_rows.append(row)

    print(f"Exporting {len(jobs)} resized image files across {len(final_by_class)} classes...", flush=True)
    ok_cnt = 0
    err_cnt = 0
    with ProcessPoolExecutor(max_workers=min(8, os.cpu_count() or 4)) as ex:
        for i, (_, ok, err) in enumerate(ex.map(export_resized_image, jobs, chunksize=200), 1):
            if ok:
                ok_cnt += 1
            else:
                err_cnt += 1
                print(f"  [ERR] {err}", flush=True)
            if i % 5000 == 0 or i == len(jobs):
                print(f"  Exported {i}/{len(jobs)} ({time.time() - t0:.1f}s)", flush=True)

    # 4. Write manifest.csv files
    fieldnames = ["rel_path", "split", "class", "domain", "source_dataset", "source_folder", "group_id", "sha1", "dhash"]
    with open(OUT_V3 / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(manifest_rows)

    with open(OUT_FROZEN / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(frozen_rows)

    # 5. Write SOURCES.md
    nonplant_meta_path = Path("data/processed/nonplant_cache/sources_meta.json")
    nonplant_sources = json.loads(nonplant_meta_path.read_text(encoding="utf-8")) if nonplant_meta_path.exists() else []
    sources_md = [
        "# AgriLLM Vision Dataset v3 — Sources & Licenses",
        "",
        "## Plant Pathology Datasets (Local Raw Archives)",
        "- **PlantVillage (`PlantVillage-Dataset-master/raw/color` + `leaf_grouping/leaf-map.json`)**: Lab leaf dataset, CC0 / Public Domain (Hughes & Salathé). Capped at ~300 images/class by whole leaf group.",
        "- **PlantDoc (`archive(14)` & `archive(13)`)**: Real field leaf photos (Singh et al., CC BY 4.0). All unique images included uncapped; out-of-scope crops (blueberry, raspberry, soybean, strawberry, cherry) mapped to `unknown`.",
        "- **Olive Leaf Diseases (`archive(3)` Roboflow + `dataset/`)**: Field olive photos (`olive_peacock_spot`, `olive_aculus_olearius`, `olive_knot`, `olive_healthy`), Roboflow augmented copies stripped and deduplicated.",
        "- **Citrus (`archive(8)/CitrusLeafPathology-14` without `-Aug`, `Citrus Leaf Disease Image`, `train/` un-augmented `IMG_*` only)**: Field citrus diseases (`citrus_greening_hlb`, `citrus_canker`, `citrus_black_spot`, `citrus_sooty_mold`, `citrus_melanose`, `citrus_anthracnose`, `citrus_bacterial_blight`, `citrus_mite`, `citrus_spider_mite`, `citrus_curl_leaf`, `citrus_curl_virus`, `citrus_nutrient_deficiency`, `citrus_dry_leaf`, `citrus_healthy`).",
        "- **Wheat (`Wheat Disease Dataset`)**: Field wheat photos (`wheat_brown_rust`, `wheat_yellow_rust`, `wheat_septoria`, `wheat_mildew`, `wheat_healthy`).",
        "- **Date Palm (`archive(11)/Date Palm data` + `palm/Palm Leaves Dataset` Healthy only)**: Field date palm photos (`date_palm_white_scale`, `date_palm_brown_spots`, `date_palm_healthy`). Ambiguous `Bug`, `Dubas` (`Mixed`), and `Honey` folders excluded.",
        "",
        "## Non-Plant Images for `unknown` Class",
    ]
    for s in nonplant_sources:
        sources_md.append(f"- **{s['dataset']}** ({s['url']}): {s['description']}. License: *{s['license']}*.")
    sources_md.append("")
    (OUT_V3 / "SOURCES.md").write_text("\n".join(sources_md), encoding="utf-8")

    # 6. Create data/vision_user_photos/<class>/ + README.md
    OUT_USER_PHOTOS.mkdir(parents=True, exist_ok=True)
    for cls in sorted(final_by_class.keys()):
        (OUT_USER_PHOTOS / cls).mkdir(parents=True, exist_ok=True)
    (OUT_USER_PHOTOS / "README.md").write_text(
        "# Tunisian Field User Photos (`data/vision_user_photos/`)\n\n"
        "Place real Tunisian field photos in the matching `<class>/` subfolder.\n"
        "Guidelines:\n"
        "- One leaf / affected organ per close-up photo, in daylight and in focus.\n"
        "- Do not mix multiple diseases in one folder; use `unknown/` for non-plant or unsupported crops.\n"
        "- These photos can be merged into future retraining runs or evaluated against `data/vision_frozen_test/`.\n",
        encoding="utf-8",
    )

    # 7. Save dataset build summary JSON
    class_summary: dict[str, dict[str, int]] = {}
    for cls in sorted(final_by_class.keys()):
        rows_c = [r for r in manifest_rows if r["class"] == cls]
        class_summary[cls] = {
            "total": len(rows_c),
            "field": sum(1 for r in rows_c if r["domain"] == "field"),
            "lab": sum(1 for r in rows_c if r["domain"] == "lab"),
            "train": sum(1 for r in rows_c if r["split"] == "train"),
            "val": sum(1 for r in rows_c if r["split"] == "val"),
            "test": sum(1 for r in rows_c if r["split"] == "test"),
            "frozen_field_test": sum(1 for r in frozen_rows if r["class"] == cls),
        }

    summary = {
        "num_classes": len(final_by_class),
        "total_images": len(manifest_rows),
        "total_field": sum(1 for r in manifest_rows if r["domain"] == "field"),
        "total_lab": sum(1 for r in manifest_rows if r["domain"] == "lab"),
        "frozen_field_test_images": len(frozen_rows),
        "dedup_stats": dict(stats_dedup),
        "export_ok": ok_cnt,
        "export_err": err_cnt,
        "classes": class_summary,
    }
    (OUT_V3 / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"Built vision_dataset_v3: {len(final_by_class)} classes, {len(manifest_rows)} images "
        f"(field={summary['total_field']}, lab={summary['total_lab']}, frozen_field_test={len(frozen_rows)}) "
        f"in {time.time() - t0:.1f}s.",
        flush=True,
    )


if __name__ == "__main__":
    main()
