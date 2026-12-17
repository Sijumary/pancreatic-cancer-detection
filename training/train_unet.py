"""Unified U-Net trainer for 2.5D/2D pancreas, tumor, or 3-class segmentation.

Key upgrades over v1:
- Leakage-free patient-level train/val DataLoaders from `manifest.csv`
- 2.5D 3-channel `[z-1, z, z+1]` default input matching ImageNet ResNet34 encoder weights
- Combined Dice + Focal (or Dice + weighted CrossEntropy) loss for severe foreground imbalance
- Validation Dice, IoU, Sensitivity, and Specificity tracking + best-checkpoint saving & early stopping
- CosineAnnealingLR scheduler + CUDA AMP mixed precision
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DEFAULT_HU_MAX,
    DEFAULT_HU_MIN,
    DEFAULT_SEED,
    MANIFEST_CSV,
    MULTICLASS_MASKS_DIR,
    MULTICLASS_MODEL_PATH,
    PANCREAS_IMAGES_DIR,
    PANCREAS_MASKS_DIR,
    PANCREAS_MODEL_PATH,
    TUMOR_IMAGES_DIR,
    TUMOR_MANIFEST_CSV,
    TUMOR_MASKS_DIR,
    TUMOR_MODEL_PATH,
    seed_everything,
)
from training.dataset import CTSegmentationDataset
from training.metrics import build_segmentation_loss, compute_binary_segmentation_metrics


def resolve_task_paths(task: str) -> Tuple[Path, Path, Path, Path]:
    """Return default `(image_dir, mask_dir, manifest_csv, model_save_path)` for `task`."""
    if task == "pancreas":
        return PANCREAS_IMAGES_DIR, PANCREAS_MASKS_DIR, MANIFEST_CSV, PANCREAS_MODEL_PATH
    if task == "tumor":
        return TUMOR_IMAGES_DIR, TUMOR_MASKS_DIR, TUMOR_MANIFEST_CSV, TUMOR_MODEL_PATH
    if task == "multiclass":
        return PANCREAS_IMAGES_DIR, MULTICLASS_MASKS_DIR, MANIFEST_CSV, MULTICLASS_MODEL_PATH
    raise ValueError(f"Unsupported task '{task}'. Choose from: pancreas, tumor, multiclass.")


def train_segmentation_model(
    task: str = "pancreas",
    image_dir: Optional[Path] = None,
    mask_dir: Optional[Path] = None,
    manifest_csv: Optional[Path] = None,
    save_path: Optional[Path] = None,
    encoder_name: str = "resnet34",
    in_channels: int = 3,
    batch_size: int = 8,
    epochs: int = 25,
    lr: float = 2e-4,
    patience: int = 7,
    target_size: Optional[Tuple[int, int]] = (256, 256),
    num_workers: int = 0,
    seed: int = DEFAULT_SEED,
) -> Dict[str, float]:
    """Train and validate a segmentation U-Net, saving the best checkpoint by validation Dice."""
    import segmentation_models_pytorch as smp
    import torch
    from torch.utils.data import DataLoader

    seed_everything(seed)
    def_img, def_mask, def_manifest, def_save = resolve_task_paths(task)
    image_dir = image_dir or def_img
    mask_dir = mask_dir or def_mask
    manifest_csv = manifest_csv or def_manifest
    save_path = save_path or def_save

    multiclass = task == "multiclass"
    num_classes = 3 if multiclass else 1

    train_ds = CTSegmentationDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        manifest_csv=manifest_csv,
        split="train",
        in_channels=in_channels,
        multiclass=multiclass,
        target_size=target_size,
        augment=True,
    )
    val_ds = CTSegmentationDataset(
        image_dir=image_dir,
        mask_dir=mask_dir,
        manifest_csv=manifest_csv,
        split="val",
        in_channels=in_channels,
        multiclass=multiclass,
        target_size=target_size,
        augment=False,
    )

    if len(train_ds) == 0:
        raise RuntimeError(
            f"No training slices found in '{image_dir}'. Run preprocessing first:\n"
            f"  python data_processing/preprocess_dataset.py"
        )

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=torch.cuda.is_available()
    )
    val_loader = (
        DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        if len(val_ds) > 0
        else None
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights="imagenet",
        in_channels=in_channels,
        classes=num_classes,
    ).to(device)

    loss_fn = build_segmentation_loss(multiclass=multiclass).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    print(
        f"Training '{task}' U-Net ({encoder_name}, in_channels={in_channels}, classes={num_classes}) "
        f"on {device} | train={len(train_ds)} slices, val={len(val_ds)} slices",
        flush=True,
    )

    best_val_dice = -1.0
    epochs_without_improvement = 0
    best_summary: Dict[str, float] = {}
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0

        for images, masks in train_loader:
            images = images.to(device, non_blocking=use_amp)
            masks = masks.to(device, non_blocking=use_amp)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(images)
                loss = loss_fn(logits, masks)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            running_loss += float(loss.item())

        scheduler.step()
        train_loss = running_loss / len(train_loader)

        # Validation phase
        val_dice = 0.0
        val_iou = 0.0
        if val_loader is not None:
            model.eval()
            dice_scores = []
            iou_scores = []
            with torch.no_grad():
                for val_images, val_masks in val_loader:
                    val_images = val_images.to(device)
                    logits = model(val_images)
                    if multiclass:
                        preds = torch.argmax(logits, dim=1).cpu().numpy()
                        trues = val_masks.numpy()
                        # Evaluate foreground tumor/pancreas Dice
                        m_pancreas = compute_binary_segmentation_metrics((preds > 0).astype(float), (trues > 0).astype(float))
                        m_tumor = compute_binary_segmentation_metrics((preds == 2).astype(float), (trues == 2).astype(float))
                        dice_scores.append(0.5 * (m_pancreas["dice"] + m_tumor["dice"]))
                        iou_scores.append(0.5 * (m_pancreas["iou"] + m_tumor["iou"]))
                    else:
                        probs = torch.sigmoid(logits).cpu().numpy()
                        trues = val_masks.numpy()
                        for b in range(probs.shape[0]):
                            metrics = compute_binary_segmentation_metrics(probs[b, 0], trues[b, 0])
                            dice_scores.append(metrics["dice"])
                            iou_scores.append(metrics["iou"])
            val_dice = float(np.mean(dice_scores)) if dice_scores else 0.0
            val_iou = float(np.mean(iou_scores)) if iou_scores else 0.0

        print(
            f"Epoch [{epoch:02d}/{epochs:02d}] | Train Loss: {train_loss:.4f} | "
            f"Val Dice: {val_dice:.4f} | Val IoU: {val_iou:.4f}",
            flush=True,
        )

        metric_for_ckpt = val_dice if val_loader is not None else -train_loss
        if metric_for_ckpt > best_val_dice:
            best_val_dice = metric_for_ckpt
            epochs_without_improvement = 0
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "task": task,
                "encoder_name": encoder_name,
                "in_channels": in_channels,
                "classes": num_classes,
                "target_size": target_size,
                "hu_window": [DEFAULT_HU_MIN, DEFAULT_HU_MAX],
                "epoch": epoch,
                "val_dice": val_dice,
                "val_iou": val_iou,
            }
            torch.save(checkpoint, save_path)
            best_summary = {"epoch": float(epoch), "train_loss": train_loss, "val_dice": val_dice, "val_iou": val_iou}
            print(f"  -> Saved new best checkpoint to {save_path} (Val Dice={val_dice:.4f})", flush=True)
        else:
            epochs_without_improvement += 1
            if val_loader is not None and epochs_without_improvement >= patience:
                print(f"Early stopping triggered after {patience} epochs without Val Dice improvement.", flush=True)
                break

    return best_summary


def build_arg_parser(default_task: str = "pancreas") -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train 2.5D/2D U-Net for pancreas or tumor segmentation.")
    parser.add_argument("--task", choices=["pancreas", "tumor", "multiclass"], default=default_task)
    parser.add_argument("--image-dir", type=Path, default=None)
    parser.add_argument("--mask-dir", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--save-path", type=Path, default=None)
    parser.add_argument("--encoder", type=str, default="resnet34")
    parser.add_argument("--in-channels", type=int, choices=[1, 3], default=3, help="3 for 2.5D, 1 for 2D.")
    parser.add_argument("--img-size", type=int, default=256, help="Square resize resolution (0 keeps native size).")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


if __name__ == "__main__":
    args = build_arg_parser("pancreas").parse_args()
    size = (args.img_size, args.img_size) if args.img_size > 0 else None
    train_segmentation_model(
        task=args.task,
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        manifest_csv=args.manifest,
        save_path=args.save_path,
        encoder_name=args.encoder,
        in_channels=args.in_channels,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        patience=args.patience,
        target_size=size,
        seed=args.seed,
    )
