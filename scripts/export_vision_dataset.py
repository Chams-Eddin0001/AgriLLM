#!/usr/bin/env python3
"""
Export ONLY verified, consented plant-vision submissions into a versioned ImageFolder dataset.
Unreviewed, rejected, or non-consented samples are NEVER exported.
Deleted photos are automatically excluded.

Usage:
    PYTHONPATH=src .venv/bin/python scripts/export_vision_dataset.py --version v2 --out_dir data/vision_datasets
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agrillm.webapi.db import get_conn, init_db
from agrillm.webapi.supabase_client import is_supabase_configured, rest_select


def export_verified_dataset(version: str, out_dir: str | Path = "data/vision_datasets") -> dict[str, Any]:
    target_root = Path(out_dir) / version
    target_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    if is_supabase_configured():
        rows = rest_select(
            "vision_submissions",
            {
                "review_status": "eq.verified",
                "consent_to_train": "eq.true",
                "select": "*",
            },
        ) or []
    else:
        init_db()
        with get_conn() as conn:
            qrows = conn.execute(
                "SELECT * FROM vision_submissions WHERE review_status = 'verified' AND consent_to_train = 1"
            ).fetchall()
            rows = [dict(r) for r in qrows]

    class_counts: Counter[str] = Counter()
    exported = 0
    for r in rows:
        # Use ONLY verified/corrected user_label; never fall back to unconfirmed predicted_label
        label = (r.get("user_label") or "").strip()
        img_path = Path(r.get("image_path") or "")
        if not label or not img_path.exists():
            # Honor deletion requests, missing files, and wrong predictions with no correction
            continue
        cls_dir = target_root / label
        cls_dir.mkdir(parents=True, exist_ok=True)
        dest = cls_dir / f"{r['id']}{img_path.suffix or '.jpg'}"
        shutil.copy2(img_path, dest)
        class_counts[label] += 1
        exported += 1

    manifest = {
        "version": version,
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "total_exported": exported,
        "class_counts": dict(sorted(class_counts.items())),
        "sources": ["user_verified_opt_in"],
        "license": "User-consented AgriLLM community submissions (EXIF stripped)",
        "policy": "Only review_status='verified' and consent_to_train=true included.",
    }
    (target_root / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Export verified consented vision samples")
    parser.add_argument("--version", required=True, help="Dataset version tag (e.g. v2)")
    parser.add_argument("--out_dir", default="data/vision_datasets", help="Base output directory")
    args = parser.parse_args()
    manifest = export_verified_dataset(args.version, args.out_dir)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
