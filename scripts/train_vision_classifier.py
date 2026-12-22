#!/usr/bin/env python3
"""
Phase 3: Train and export AgriLLM Vision Classifier v3.

Features:
  - Uses shared preprocessing/augmentations from `agrillm.inference.vision_preprocess`
  - Reads `data/vision_dataset_v3/` (`train/`, `val/`, `manifest.csv`)
  - Balanced sampling: balances classes AND ensures >=50% field images per class where available
  - Label smoothing (0.1), CosineAnnealingLR, AdamW
  - Early stopping on FIELD-val macro-F1 (not lab accuracy)
  - Post-hoc temperature scaling calibrated on field-val logits
  - Exports TorchScript (.pt) + single self-contained ONNX (.onnx) + metadata JSON
  - Verifies PyTorch vs ONNX numerical parity & runs 20 sample images through VisionClassifier
  - Saves ONLY to `checkpoints/candidates/vision_v3/` (never overwrites active model)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets

# Ensure repo src/ is importable
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from agrillm.inference.vision_classifier import VisionClassifier, load_vision_thresholds
from agrillm.inference.vision_preprocess import build_eval_transform, build_train_transform


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train AgriLLM Vision Classifier v3")
    p.add_argument("--data_dir", type=str, default="data/vision_dataset_v3")
    p.add_argument("--output_dir", type=str, default="checkpoints/candidates/vision_v3")
    p.add_argument("--model_name", type=str, default="mobilenet_v3_large", choices=["mobilenet_v3_large", "convnext_tiny"])
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_domain_lookup(manifest_path: Path) -> dict[str, str]:
    """Map `split/class/filename` -> `field` or `lab`."""
    if not manifest_path.exists():
        return {}
    out: dict[str, str] = {}
    with open(manifest_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["rel_path"]] = row["domain"]
    return out


class ManifestImageDataset(Dataset):
    def __init__(self, split_dir: Path, split_name: str, domain_map: dict[str, str], transform=None) -> None:
        self.folder = datasets.ImageFolder(str(split_dir))
        self.classes = self.folder.classes
        self.samples = self.folder.samples
        self.targets = self.folder.targets
        self.transform = transform
        self.domains: list[str] = []
        for path_str, _ in self.samples:
            p = Path(path_str)
            rel = f"{split_name}/{p.parent.name}/{p.name}"
            self.domains.append(domain_map.get(rel, "field"))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path_str, target = self.samples[idx]
        with Image.open(path_str) as im:
            img = im.convert("RGB")
            if self.transform is not None:
                img = self.transform(img)
        return img, target


def build_balanced_sampler(ds: ManifestImageDataset, field_share: float = 0.55) -> WeightedRandomSampler:
    """
    Assign per-sample weights so every class has equal expected draw count,
    and within classes having both field & lab images, >=50% (default 55%)
    of sampled images come from `field`.
    """
    counts: dict[tuple[int, str], int] = Counter(zip(ds.targets, ds.domains))
    has_field = {c: counts.get((c, "field"), 0) > 0 for c in range(len(ds.classes))}
    has_lab = {c: counts.get((c, "lab"), 0) > 0 for c in range(len(ds.classes))}

    weights = []
    for target, dom in zip(ds.targets, ds.domains):
        n_dom = max(1, counts[(target, dom)])
        if has_field[target] and has_lab[target]:
            share = field_share if dom == "field" else (1.0 - field_share)
            w = share / n_dom
        else:
            w = 1.0 / n_dom
        weights.append(w)

    return WeightedRandomSampler(
        weights=torch.DoubleTensor(weights),
        num_samples=len(ds),
        replacement=True,
    )


def build_model(model_name: str, num_classes: int) -> nn.Module:
    import torchvision.models as tvm

    if model_name == "convnext_tiny":
        model = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.DEFAULT)
        in_f = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_f, num_classes)
        return model

    model = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.DEFAULT)
    in_f = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(in_f, num_classes)
    return model


def build_crop_map(classes: list[str], label_map_yaml: Path) -> dict[str, str]:
    if label_map_yaml.exists():
        import yaml
        cfg = yaml.safe_load(label_map_yaml.read_text(encoding="utf-8")) or {}
        yaml_map = cfg.get("crop_map", {})
        if yaml_map:
            return {c: yaml_map.get(c, c.split("_")[0]) for c in classes}

    out = {}
    for c in classes:
        if c == "unknown":
            out[c] = "unknown"
        elif c.startswith("date_palm_"):
            out[c] = "date"
        elif c.startswith("citrus_"):
            out[c] = "orange"
        elif c.startswith("cucurbit_"):
            out[c] = "zucchini"
        else:
            out[c] = c.split("_")[0]
    return out


def calibrate_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Find scalar temperature T in [0.5, 5.0] minimizing NLL on validation logits."""
    if len(labels) == 0:
        return 1.35
    logits_t = torch.from_numpy(logits).float()
    labels_t = torch.from_numpy(labels).long()
    ce = nn.CrossEntropyLoss()

    best_t = 1.0
    best_nll = float("inf")
    for t in np.linspace(0.5, 4.0, 71):
        with torch.no_grad():
            nll = float(ce(logits_t / float(t), labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)

    # Fine search around best_t
    for t in np.linspace(max(0.5, best_t - 0.1), min(5.0, best_t + 0.1), 41):
        with torch.no_grad():
            nll = float(ce(logits_t / float(t), labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)

    return round(best_t, 4)


def export_single_onnx(model: nn.Module, dummy: torch.Tensor, onnx_path: Path) -> None:
    """Export single self-contained ONNX file (no external .onnx.data file)."""
    import onnx

    tmp_path = onnx_path.with_suffix(".tmp.onnx")
    torch.onnx.export(
        model,
        dummy,
        str(tmp_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch_size"}, "logits": {0: "batch_size"}},
        opset_version=14,
        dynamo=False,
    )
    m = onnx.load(str(tmp_path), load_external_data=True)
    onnx.save_model(m, str(onnx_path), save_as_external_data=False)
    tmp_path.unlink(missing_ok=True)
    tmp_data = Path(str(tmp_path) + ".data")
    tmp_data.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    domain_map = load_domain_lookup(data_dir / "manifest.csv")
    train_ds = ManifestImageDataset(
        data_dir / "train",
        "train",
        domain_map,
        transform=build_train_transform(args.img_size),
    )
    val_ds = ManifestImageDataset(
        data_dir / "val",
        "val",
        domain_map,
        transform=build_eval_transform(args.img_size),
    )
    assert train_ds.classes == val_ds.classes, "Train and val classes must match!"
    classes = train_ds.classes
    num_classes = len(classes)

    sampler = build_balanced_sampler(train_ds, field_share=0.55)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    val_is_field = np.array([d == "field" for d in val_ds.domains], dtype=bool)
    has_field_val = bool(np.any(val_is_field))
    print(
        f"Training {args.model_name} on {device} | classes={num_classes} | "
        f"train={len(train_ds)} | val={len(val_ds)} (field_val={int(val_is_field.sum())})",
        flush=True,
    )

    model = build_model(args.model_name, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    best_score = -1.0
    best_state = None
    best_val_logits = None
    best_val_targets = None
    no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                logits = model(imgs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * len(labels)
            correct += int((logits.argmax(dim=-1) == labels).sum().item())
            total += len(labels)

        scheduler.step()
        train_acc = correct / max(1, total)

        # Evaluate on val
        model.eval()
        all_logits: list[np.ndarray] = []
        all_targets: list[np.ndarray] = []
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs = imgs.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    logits = model(imgs)
                all_logits.append(logits.float().cpu().numpy())
                all_targets.append(labels.numpy())

        val_logits = np.vstack(all_logits)
        val_targets = np.concatenate(all_targets)
        val_preds = val_logits.argmax(axis=1)

        overall_val_acc = float(np.mean(val_preds == val_targets))
        overall_val_f1 = float(f1_score(val_targets, val_preds, average="macro", zero_division=0))

        if has_field_val:
            fv_targets = val_targets[val_is_field]
            fv_preds = val_preds[val_is_field]
            fv_acc = float(np.mean(fv_preds == fv_targets))
            fv_f1 = float(f1_score(fv_targets, fv_preds, average="macro", zero_division=0))
            monitor_score = fv_f1
        else:
            fv_acc, fv_f1 = overall_val_acc, overall_val_f1
            monitor_score = overall_val_f1

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | Loss: {total_loss/max(1,total):.4f} | "
            f"Train Acc: {train_acc*100:.1f}% | Val Acc: {overall_val_acc*100:.1f}% | "
            f"Field-Val Acc: {fv_acc*100:.1f}% | Field-Val Macro-F1: {fv_f1:.4f}",
            flush=True,
        )

        if monitor_score > best_score:
            best_score = monitor_score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_logits = val_logits
            best_val_targets = val_targets
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (best field-val macro-F1={best_score:.4f}).", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Calibrate temperature on field-val (or overall val if no field-val)
    if best_val_logits is not None and best_val_targets is not None:
        cal_logits = best_val_logits[val_is_field] if has_field_val else best_val_logits
        cal_targets = best_val_targets[val_is_field] if has_field_val else best_val_targets
        temperature = calibrate_temperature(cal_logits, cal_targets)
    else:
        temperature = 1.35
    print(f"Calibrated temperature (field-val): T={temperature}", flush=True)

    # Export TorchScript + single-file ONNX
    model.eval().to("cpu")
    dummy = torch.randn(1, 3, args.img_size, args.img_size)

    pt_path = out_dir / "vision_classifier.pt"
    traced = torch.jit.trace(model, dummy)
    traced.save(str(pt_path))

    onnx_path = out_dir / "vision_classifier.onnx"
    export_single_onnx(model, dummy, onnx_path)
    onnx_size_mb = onnx_path.stat().st_size / (1024 * 1024)
    print(f"Exported TorchScript ({pt_path}) and single-file ONNX ({onnx_path}, {onnx_size_mb:.2f} MB)", flush=True)

    # Verify PyTorch vs ONNX numerical parity
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    test_batch = torch.randn(8, 3, args.img_size, args.img_size)
    with torch.no_grad():
        pt_out = model(test_batch).numpy()
    ort_out = sess.run(None, {in_name: test_batch.numpy()})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"PyTorch vs ONNX parity max abs diff: {max_abs_diff:.6e}", flush=True)
    if max_abs_diff > 1e-3:
        raise RuntimeError(f"ONNX parity check failed: max_abs_diff={max_abs_diff}")

    # Save classes JSON with calibrated temperature + thresholds from configs/
    thresholds = load_vision_thresholds()
    thresholds["temperature"] = temperature
    crop_map = build_crop_map(classes, REPO_ROOT / "configs/vision_label_map.yaml")
    classes_meta = {
        "version": "vision_v3",
        "model_name": args.model_name,
        "img_size": args.img_size,
        "temperature": temperature,
        "thresholds": thresholds,
        "classes": classes,
        "crop_map": crop_map,
        "best_field_val_macro_f1": round(best_score, 4),
        "onnx_size_mb": round(onnx_size_mb, 2),
        "parity_max_abs_diff": max_abs_diff,
    }
    classes_path = out_dir / "vision_classifier_classes.json"
    classes_path.write_text(json.dumps(classes_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    # Smoke test 20 sample images through real VisionClassifier
    clf = VisionClassifier(onnx_path, classes_meta)
    sample_paths = [p for p, _ in val_ds.samples[:20]]
    smoke_ok = 0
    for sp in sample_paths:
        with Image.open(sp) as im:
            preds = clf.predict(im, top_k=3)
            status, cands, likely, conf = clf.format_candidates(preds, lang="en")
            if len(preds) == 3 and status in ("healthy", "preliminary", "uncertain"):
                smoke_ok += 1
    print(f"Real VisionClassifier smoke test: {smoke_ok}/{len(sample_paths)} images passed.", flush=True)

    summary = {
        "model_name": args.model_name,
        "num_classes": num_classes,
        "best_field_val_macro_f1": round(best_score, 4),
        "temperature": temperature,
        "onnx_size_mb": round(onnx_size_mb, 2),
        "parity_max_abs_diff": max_abs_diff,
        "smoke_passed": smoke_ok,
        "smoke_total": len(sample_paths),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
