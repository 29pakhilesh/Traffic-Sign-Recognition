#!/usr/bin/env python3
"""Train GTSRB classifiers: ResNet18 (ImageNet transfer learning) or CNN baseline."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from tqdm import tqdm

from traffic_adas.gtsrb_labels import NUM_CLASSES
from traffic_adas.model import GTSRB_MEAN, GTSRB_STD, IMAGENET_MEAN, IMAGENET_STD, build_model


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(
    *,
    architecture: str,
    img_size: int,
    train: bool,
) -> transforms.Compose:
    arch = architecture.lower()
    if arch == "resnet18":
        mean, std = IMAGENET_MEAN, IMAGENET_STD
        if train:
            return transforms.Compose(
                [
                    transforms.Resize((img_size, img_size)),
                    transforms.RandomRotation(25),
                    transforms.RandomAffine(degrees=0, translate=(0.06, 0.06), scale=(0.85, 1.15)),
                    transforms.ColorJitter(0.35, 0.35, 0.35, 0.12),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=mean, std=std),
                ]
            )
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    mean, std = GTSRB_MEAN, GTSRB_STD
    if train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomRotation(15),
                transforms.ColorJitter(0.25, 0.25, 0.25, 0.1),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


def _normalize_name(architecture: str) -> str:
    return "imagenet" if architecture.lower() == "resnet18" else "gtsrb"


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total, correct, loss_sum = 0, 0, 0.0
    criterion = nn.CrossEntropyLoss()
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss_sum += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += images.size(0)
    return correct / max(total, 1), loss_sum / max(total, 1)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    model.train()
    total, correct, loss_sum = 0, 0, 0.0
    for images, targets in tqdm(loader, desc="train", leave=False):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * images.size(0)
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += images.size(0)
    return correct / max(total, 1), loss_sum / max(total, 1)


def _split_optimizer_params(model: nn.Module, architecture: str, lr: float, backbone_scale: float):
    arch = architecture.lower()
    if arch != "resnet18":
        return [{"params": model.parameters(), "lr": lr}]
    backbone, head = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("fc."):
            head.append(p)
        else:
            backbone.append(p)
    return [
        {"params": backbone, "lr": lr * backbone_scale},
        {"params": head, "lr": lr},
    ]


def main() -> None:
    epilog = """
Dataset layout (torchvision GTSRB):
  DATA_DIR/gtsrb/GTSRB/Training/   (train)
  DATA_DIR/gtsrb/GTSRB/Final_Test/Images/ + DATA_DIR/gtsrb/GT-final_test.csv (test)
If SSL download fails, place official zips under DATA_DIR/gtsrb/ and use --no-download.
"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, epilog=epilog)
    parser.add_argument("--data-dir", type=Path, default=None, help="GTSRB root (default: ../data from backend)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Checkpoints (default: backend/outputs)")
    parser.add_argument("--architecture", choices=("resnet18", "cnn"), default="resnet18")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--lr", type=float, default=3e-4, help="Head learning rate (ResNet backbone uses --backbone-lr-scale)")
    parser.add_argument("--backbone-lr-scale", type=float, default=0.25)
    parser.add_argument("--img-size", type=int, default=128)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--no-pretrained", action="store_true", help="Random init (not recommended for ResNet18)")
    args = parser.parse_args()
    if args.architecture == "cnn" and args.img_size != 32:
        parser.error("CNN baseline requires --img-size 32 (fixed feature map). Use resnet18 for larger inputs.")

    backend_root = Path(__file__).resolve().parents[1]
    repo_root = backend_root.parent
    data_dir = args.data_dir or (repo_root / "data")
    out_dir = args.out_dir or (backend_root / "outputs")

    set_seed(args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        full_train = datasets.GTSRB(
            root=data_dir,
            split="train",
            download=not args.no_download,
            transform=build_transforms(architecture=args.architecture, img_size=args.img_size, train=True),
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            "Failed to prepare GTSRB training split. Fix SSL or use --no-download with data in DATA_DIR/gtsrb."
        ) from exc

    n = len(full_train)
    indices = list(range(n))
    random.shuffle(indices)
    n_val = int(n * args.val_fraction)
    val_idx, train_idx = indices[:n_val], indices[n_val:]
    train_ds = Subset(full_train, train_idx)

    base_eval = datasets.GTSRB(
        root=data_dir,
        split="train",
        download=False,
        transform=build_transforms(architecture=args.architecture, img_size=args.img_size, train=False),
    )
    val_ds = Subset(base_eval, val_idx)

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
    )

    test_ds = datasets.GTSRB(
        root=data_dir,
        split="test",
        download=not args.no_download,
        transform=build_transforms(architecture=args.architecture, img_size=args.img_size, train=False),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
    )

    model = build_model(args.architecture, NUM_CLASSES, pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    param_groups = _split_optimizer_params(model, args.architecture, args.lr, args.backbone_lr_scale)
    optimizer = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=4)

    normalize = _normalize_name(args.architecture)
    best_val = 0.0
    history: list[dict] = []

    for epoch in range(1, args.epochs + 1):
        tr_acc, tr_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        va_acc, va_loss = evaluate(model, val_loader, device)
        scheduler.step(va_acc)
        history.append(
            {
                "epoch": epoch,
                "train_acc": tr_acc,
                "train_loss": tr_loss,
                "val_acc": va_acc,
                "val_loss": va_loss,
            }
        )
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train acc={tr_acc:.4f} loss={tr_loss:.4f} | "
            f"val acc={va_acc:.4f} loss={va_loss:.4f}"
        )
        if va_acc > best_val:
            best_val = va_acc
            ckpt = {
                "model_state": model.state_dict(),
                "num_classes": NUM_CLASSES,
                "img_size": args.img_size,
                "architecture": args.architecture,
                "normalize": normalize,
                "epoch": epoch,
                "val_acc": va_acc,
            }
            torch.save(ckpt, out_dir / "best_model.pt")

    (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    ckpt_path = out_dir / "best_model.pt"
    if ckpt_path.exists():
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True)["model_state"])
    te_acc, te_loss = evaluate(model, test_loader, device)
    print(f"Test accuracy: {te_acc:.4f}  (loss={te_loss:.4f})")
    metrics = {
        "architecture": args.architecture,
        "best_val_acc": best_val,
        "test_acc": te_acc,
        "test_loss": te_loss,
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
