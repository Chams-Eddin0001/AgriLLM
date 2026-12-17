#!/usr/bin/env python3
"""
Training and ONNX/TorchScript export script for AgriLLM's lightweight vision classifier.

Designed to train a fast MobileNetV3 or ConvNeXt-Tiny model on multi-crop plant disease
datasets (PlantVillage, Olive Tree Disease, Wheat Rust, PlantDoc) and export both:
  1. checkpoints/vision_classifier.pt (TorchScript - sub-150ms on CPU)
  2. checkpoints/vision_classifier.onnx (ONNX format)
  3. checkpoints/vision_classifier_classes.json (Metadata & crop mapping)

Usage:
    python scripts/train_vision_classifier.py --data_dir /path/to/dataset --epochs 10 --batch_size 32
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def parse_args():
    parser = argparse.ArgumentParser(description="Train lightweight multi-crop vision classifier")
    parser.add_argument("--data_dir", type=str, default="data/plant_images", help="Path to ImageFolder dataset")
    parser.add_argument("--output_dir", type=str, default="checkpoints", help="Output directory for model & classes")
    parser.add_argument("--model_name", type=str, default="mobilenet_v3_large", choices=["mobilenet_v3_large", "mobilenet_v3_small", "convnext_tiny"])
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--img_size", type=int, default=224, help="Input image resolution")
    parser.add_argument("--test_dir", type=str, default=None, help="Frozen held-out test ImageFolder (never used in training)")
    parser.add_argument("--version", type=str, default="v1", help="Model version tag for registry")
    return parser.parse_args()


class TransformSubset(torch.utils.data.Dataset):
    """Apply separate train/val transforms cleanly on random_split subsets."""

    def __init__(self, subset, transform=None):
        self.subset = subset
        self.transform = transform

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, label = self.subset[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, label


def build_model(model_name: str, num_classes: int) -> nn.Module:
    import torchvision.models as tvm

    if model_name == "mobilenet_v3_large":
        model = tvm.mobilenet_v3_large(weights=tvm.MobileNet_V3_Large_Weights.DEFAULT)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    elif model_name == "mobilenet_v3_small":
        model = tvm.mobilenet_v3_small(weights=tvm.MobileNet_V3_Small_Weights.DEFAULT)
        in_features = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_features, num_classes)
    else:
        model = tvm.convnext_tiny(weights=tvm.ConvNeXt_Tiny_Weights.DEFAULT)
        in_features = model.classifier[2].in_features
        model.classifier[2] = nn.Linear(in_features, num_classes)

    return model


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"🚀 Training vision classifier using {device} (Architecture: {args.model_name})")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path(args.data_dir)
    if not data_dir.exists():
        print(f"⚠️ Dataset directory {data_dir} not found. Creating placeholder structure...")
        data_dir.mkdir(parents=True, exist_ok=True)
        print("To train on real data, download PlantVillage / Olive Knot datasets into subfolders:")
        print("  data/plant_images/olive_knot/...")
        print("  data/plant_images/olive_peacock_spot/...")
        print("  data/plant_images/tomato_early_blight/...")
        return

    train_tf = transforms.Compose([
        transforms.RandomResizedCrop(args.img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(p=0.2),
        transforms.RandomRotation(degrees=20),
        transforms.RandomAffine(degrees=0, translate=(0.08, 0.08), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    val_tf = transforms.Compose([
        transforms.Resize(int(args.img_size * 1.14)),
        transforms.CenterCrop(args.img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    full_dataset = datasets.ImageFolder(str(data_dir))
    classes = full_dataset.classes
    num_classes = len(classes)
    print(f"🌿 Detected {num_classes} classes across {len(full_dataset)} images: {classes[:5]}...")

    # Build crop mapping from class names (handle multi-word prefixes like fava_bean)
    crop_map = {}
    for c in classes:
        if c.startswith("fava_"):
            crop_map[c] = "fava_bean"
        elif c.startswith("citrus_"):
            crop_map[c] = "orange"
        elif c.startswith("cucurbit_"):
            crop_map[c] = "zucchini"
        elif c in ("leaf_chewing_pest", "shot_hole", "foliar_chlorosis"):
            crop_map[c] = "general"
        else:
            crop_map[c] = c.split("_")[0].lower()

    val_size = max(1, int(0.15 * len(full_dataset)))
    train_size = len(full_dataset) - val_size
    gen = torch.Generator().manual_seed(42)
    train_raw, val_raw = random_split(full_dataset, [train_size, val_size], generator=gen)
    train_ds = TransformSubset(train_raw, transform=train_tf)
    val_ds = TransformSubset(val_raw, transform=val_tf)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=min(4, os.cpu_count() or 2),
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(4, os.cpu_count() or 2),
        pin_memory=torch.cuda.is_available(),
    )

    # Class balancing via inverse-frequency loss weights
    from collections import Counter

    label_counts = Counter(full_dataset.targets[i] for i in train_raw.indices)
    total_train = sum(label_counts.values())
    class_weights = torch.tensor(
        [total_train / (num_classes * max(1, label_counts[c])) for c in range(num_classes)],
        dtype=torch.float32,
        device=device,
    )
    model = build_model(args.model_name, num_classes).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())

    best_val_acc = 0.0
    best_state = None
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss, correct, total = 0.0, 0, 0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                outputs = model(imgs)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            total_loss += loss.item() * len(labels)
            preds = outputs.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += len(labels)

        scheduler.step()
        train_acc = correct / max(1, total)

        # Validation
        model.eval()
        val_correct, val_total = 0, 0
        with torch.no_grad():
            for imgs, labels in val_loader:
                imgs, labels = imgs.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=torch.cuda.is_available()):
                    outputs = model(imgs)
                preds = outputs.argmax(dim=-1)
                val_correct += (preds == labels).sum().item()
                val_total += len(labels)

        val_acc = val_correct / max(1, val_total)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"Epoch {epoch:02d}/{args.epochs:02d} | Train Loss: {total_loss/max(1,total):.4f} | Train Acc: {train_acc*100:.1f}% | Val Acc: {val_acc*100:.1f}% (Best: {best_val_acc*100:.1f}%)")

    if best_state is not None:
        model.load_state_dict(best_state)

    # Export TorchScript for sub-150ms inference
    print("\n📦 Exporting TorchScript model...")
    model.eval().to("cpu")
    dummy_input = torch.randn(1, 3, args.img_size, args.img_size)
    traced_model = torch.jit.trace(model, dummy_input)
    pt_path = out_dir / "vision_classifier.pt"
    traced_model.save(str(pt_path))
    print(f"  -> Saved TorchScript: {pt_path}")

    # Export metadata JSON
    meta_path = out_dir / "vision_classifier_classes.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"classes": classes, "crop_map": crop_map, "img_size": args.img_size}, f, indent=2, ensure_ascii=False)
    print(f"  -> Saved class metadata: {meta_path}")

    # Optional ONNX export
    try:
        onnx_path = out_dir / "vision_classifier.onnx"
        torch.onnx.export(
            model,
            dummy_input,
            str(onnx_path),
            input_names=["input"],
            output_names=["output"],
            dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}},
            opset_version=14,
        )
        print(f"  -> Saved ONNX model: {onnx_path}")
    except Exception as e:
        print(f"  (ONNX export skipped: {e})")

    # Frozen held-out test set evaluation + metrics JSON + promotion gate
    eval_loader = val_loader
    if args.test_dir and Path(args.test_dir).exists():
        test_ds = datasets.ImageFolder(str(args.test_dir), transform=val_tf)
        eval_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model.eval()
    all_targets: list[int] = []
    all_probs = []
    with torch.no_grad():
        for imgs, labels in eval_loader:
            logits = model(imgs)
            probs = torch.softmax(logits / 1.35, dim=-1).cpu().numpy()
            all_targets.extend(labels.tolist())
            all_probs.append(probs)

    if all_targets:
        import numpy as np
        from scripts.vision_registry import compute_classification_metrics, register_and_maybe_promote

        metrics = compute_classification_metrics(all_targets, np.vstack(all_probs), classes)
        metrics["version"] = args.version
        (out_dir / "vision_classifier_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        if (out_dir / "vision_classifier.onnx").exists():
            promoted, reason = register_and_maybe_promote(
                args.version, out_dir / "vision_classifier.onnx", meta_path, metrics
            )
            print(f"📊 Registry ({args.version}): {reason}")

    print("✅ Training & export completed successfully!")


if __name__ == "__main__":
    main()
