#!/usr/bin/env python3
"""
Download 400 freely licensed non-plant images (animals, buildings/objects, food/fruit, human scenes)
via HuggingFace Datasets Server API into data/processed/nonplant_cache/ for the `unknown` class.
"""

from __future__ import annotations

import io
import json
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageOps

OUT_DIR = Path("data/processed/nonplant_cache")

SOURCES = [
    {
        "dataset": "zh-plus/tiny-imagenet",
        "split": "valid",
        "offset": 0,
        "count": 150,
        "tag": "tinyimagenet",
        "license": "ImageNet Research & Educational Use (zh-plus/tiny-imagenet)",
        "url": "https://huggingface.co/datasets/zh-plus/tiny-imagenet",
        "description": "General non-plant scenes: buildings, streets, vehicles, everyday objects, animals",
    },
    {
        "dataset": "timm/oxford-iiit-pet",
        "split": "train",
        "offset": 0,
        "count": 100,
        "tag": "pet",
        "license": "CC BY-SA 4.0 (Oxford-IIIT Pet Dataset)",
        "url": "https://huggingface.co/datasets/timm/oxford-iiit-pet",
        "description": "Animals (cats and dogs in outdoor/indoor environments)",
    },
    {
        "dataset": "ethz/food101",
        "split": "validation",
        "offset": 0,
        "count": 100,
        "tag": "food",
        "license": "Food-101 / Research & Open Use (ETH Zurich)",
        "url": "https://huggingface.co/datasets/ethz/food101",
        "description": "Prepared foods, fruits, bowls, plates",
    },
    {
        "dataset": "Bingsu/Human_Action_Recognition",
        "split": "train",
        "offset": 0,
        "count": 50,
        "tag": "human",
        "license": "Public / HuggingFace Bingsu/Human_Action_Recognition",
        "url": "https://huggingface.co/datasets/Bingsu/Human_Action_Recognition",
        "description": "Human actions, hands, indoor/outdoor everyday activities",
    },
]


def fetch_json(url: str) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "AgriLLM-DatasetBuilder/1.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read())


def download_one(item: tuple[str, Path]) -> bool:
    img_url, dest = item
    if dest.exists():
        return True
    try:
        req = urllib.request.Request(img_url, headers={"User-Agent": "AgriLLM-DatasetBuilder/1.0"})
        with urllib.request.urlopen(req, timeout=15) as r:
            raw = r.read()
        with Image.open(io.BytesIO(raw)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            w, h = im.size
            if max(w, h) > 512:
                im.thumbnail((512, 512), Image.Resampling.LANCZOS)
            im.save(dest, format="JPEG", quality=92)
        return True
    except Exception:
        return False


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, Path]] = []

    for src in SOURCES:
        tag_dir = OUT_DIR / src["tag"]
        tag_dir.mkdir(parents=True, exist_ok=True)
        existing = list(tag_dir.glob("*.jpg"))
        if len(existing) >= src["count"]:
            print(f"[{src['tag']}] Already have {len(existing)} images, skipping fetch.", flush=True)
            continue

        fetched = 0
        offset = src["offset"]
        while fetched < src["count"]:
            batch_len = min(50, src["count"] - fetched)
            api_url = (
                f"https://datasets-server.huggingface.co/rows"
                f"?dataset={src['dataset']}&config=default&split={src['split']}"
                f"&offset={offset}&length={batch_len}"
            )
            try:
                data = fetch_json(api_url)
            except Exception as e:
                print(f"  [WARN] {src['dataset']} failed at offset={offset}: {e}", flush=True)
                break
            rows = data.get("rows", [])
            if not rows:
                break
            for idx, r in enumerate(rows):
                row = r.get("row", {})
                img_obj = row.get("image") or row.get("img")
                if isinstance(img_obj, dict) and img_obj.get("src"):
                    dest = tag_dir / f"{src['tag']}_{offset + idx:04d}.jpg"
                    jobs.append((img_obj["src"], dest))
            fetched += len(rows)
            offset += len(rows)

    print(f"Downloading {len(jobs)} non-plant images...", flush=True)
    ok = 0
    with ThreadPoolExecutor(max_workers=12) as ex:
        for res in ex.map(download_one, jobs):
            if res:
                ok += 1
    meta_path = OUT_DIR / "sources_meta.json"
    meta_path.write_text(json.dumps(SOURCES, indent=2), encoding="utf-8")
    total = len(list(OUT_DIR.rglob("*.jpg")))
    print(f"Done: downloaded {ok}/{len(jobs)} new images; total cached={total}", flush=True)


if __name__ == "__main__":
    main()
