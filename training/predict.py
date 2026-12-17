"""Checkpoint loader and single-slice segmentation inference + overlay visualization."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    LEGACY_PANCREAS_MODEL_PATH,
    OUTPUTS_DIR,
    PANCREAS_IMAGES_DIR,
    PANCREAS_MASKS_DIR,
    PANCREAS_MODEL_PATH,
    resolve_model_path,
)
from training.dataset import discover_dataset_filenames, load_slice_and_mask_arrays
from training.metrics import compute_binary_segmentation_metrics


def load_unet_checkpoint(model_path: Path, device: Any = None) -> Tuple[Any, Dict[str, Any]]:
    """Load either a structured v2 checkpoint dict or a legacy raw `state_dict` `.pth` file.

    Automatically inspects `encoder.conv1.weight` and `segmentation_head.0.weight` so both
    1-channel (2D) and 3-channel (2.5D) checkpoints load without shape mismatches.
    """
    import segmentation_models_pytorch as smp
    import torch

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Segmentation checkpoint not found at '{model_path}'. Train one with:\n"
            f"  python training/train_unet.py --task pancreas"
        )

    raw_ckpt = torch.load(str(model_path), map_location=device, weights_only=False)
    if isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt:
        state_dict = raw_ckpt["model_state_dict"]
        meta = {k: v for k, v in raw_ckpt.items() if k != "model_state_dict"}
    else:
        state_dict = raw_ckpt
        meta = {}

    conv1_weight = state_dict.get("encoder.conv1.weight")
    head_weight = state_dict.get("segmentation_head.0.weight")

    in_channels = int(meta.get("in_channels", conv1_weight.shape[1] if conv1_weight is not None else 1))
    classes = int(meta.get("classes", head_weight.shape[0] if head_weight is not None else 1))
    encoder_name = str(meta.get("encoder_name", "resnet34"))

    model = smp.Unet(
        encoder_name=encoder_name,
        encoder_weights=None,
        in_channels=in_channels,
        classes=classes,
    )
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    meta.update({"in_channels": in_channels, "classes": classes, "encoder_name": encoder_name})
    return model, meta


def predict_single_slice(
    model_path: Optional[Path] = None,
    image_path: Optional[Path] = None,
    mask_path: Optional[Path] = None,
    save_path: Optional[Path] = OUTPUTS_DIR / "slice_prediction.png",
    show: bool = False,
) -> Dict[str, Any]:
    """Run U-Net inference on a single CT slice PNG and save a visual overlay report."""
    import matplotlib.pyplot as plt
    import torch

    resolved_model = model_path or resolve_model_path(PANCREAS_MODEL_PATH, LEGACY_PANCREAS_MODEL_PATH)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, meta = load_unet_checkpoint(resolved_model, device=device)

    if image_path is None:
        candidates = discover_dataset_filenames(PANCREAS_IMAGES_DIR, PANCREAS_MASKS_DIR)
        if not candidates:
            raise FileNotFoundError(f"No slice PNGs found in '{PANCREAS_IMAGES_DIR}'.")
        image_path = PANCREAS_IMAGES_DIR / candidates[0]
        if mask_path is None and (PANCREAS_MASKS_DIR / candidates[0]).exists():
            mask_path = PANCREAS_MASKS_DIR / candidates[0]

    in_channels = meta["in_channels"]
    if mask_path is not None and Path(mask_path).exists():
        img_chw, gt_mask = load_slice_and_mask_arrays(image_path, mask_path, in_channels=in_channels)
        gt_2d = gt_mask[0] if gt_mask.ndim == 3 else (gt_mask > 0).astype(np.float32)
    else:
        raw = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if raw is None:
            raise FileNotFoundError(f"Could not read image '{image_path}'.")
        if raw.ndim == 2:
            hwc = raw[:, :, None] if in_channels == 1 else np.repeat(raw[:, :, None], 3, axis=2)
        else:
            hwc = raw[:, :, 1:2] if in_channels == 1 else raw[:, :, :3]
        img_chw = np.transpose(hwc.astype(np.float32) / 255.0, (2, 0, 1))
        gt_2d = None

    orig_h, orig_w = img_chw.shape[1], img_chw.shape[2]
    target_size = meta.get("target_size")
    infer_chw = img_chw
    if target_size and (orig_h, orig_w) != tuple(target_size):
        th, tw = target_size
        resized = cv2.resize(np.transpose(img_chw, (1, 2, 0)), (tw, th), interpolation=cv2.INTER_LINEAR)
        resized = resized[:, :, None] if resized.ndim == 2 else resized
        infer_chw = np.transpose(resized, (2, 0, 1))

    tensor = torch.from_numpy(infer_chw).unsqueeze(0).float().to(device)
    with torch.no_grad():
        logits = model(tensor)
        if meta["classes"] > 1:
            probs = torch.softmax(logits, dim=1)
            pred_map = (1.0 - probs[0, 0]).cpu().numpy()
        else:
            pred_map = torch.sigmoid(logits)[0, 0].cpu().numpy()

    if (pred_map.shape[0], pred_map.shape[1]) != (orig_h, orig_w):
        pred_map = cv2.resize(pred_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    metrics = compute_binary_segmentation_metrics(pred_map, gt_2d) if gt_2d is not None else {}
    center_slice = img_chw[img_chw.shape[0] // 2]

    ncols = 4 if gt_2d is not None else 3
    fig, axes = plt.subplots(1, ncols, figsize=(4 * ncols, 4))
    axes[0].set_title("CT Slice (HU Windowed)")
    axes[0].imshow(center_slice, cmap="gray")
    axes[0].axis("off")

    axes[1].set_title("Predicted Probability")
    axes[1].imshow(pred_map, cmap="magma", vmin=0.0, vmax=1.0)
    axes[1].axis("off")

    axes[2].set_title("Binary Overlay (>= 0.5)")
    axes[2].imshow(center_slice, cmap="gray")
    axes[2].imshow(np.ma.masked_where(pred_map < 0.5, pred_map), alpha=0.55, cmap="autumn", vmin=0.0, vmax=1.0)
    axes[2].axis("off")

    if gt_2d is not None:
        axes[3].set_title(f"Ground Truth (Dice={metrics['dice']:.3f})")
        axes[3].imshow(center_slice, cmap="gray")
        axes[3].imshow(np.ma.masked_where(gt_2d < 0.5, gt_2d), alpha=0.50, cmap="winter")
        axes[3].axis("off")

    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(str(save_path), dpi=150)
        print(f"Saved prediction visualization to {save_path}")
    if show:
        plt.show()
    plt.close(fig)

    return {"image_path": str(image_path), "metrics": metrics, "max_probability": float(np.max(pred_map))}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run single-slice segmentation inference and save overlay.")
    parser.add_argument("--model", type=Path, default=None, help="Path to .pth U-Net checkpoint.")
    parser.add_argument("--image", type=Path, default=None, help="Path to input slice PNG.")
    parser.add_argument("--mask", type=Path, default=None, help="Optional ground-truth mask PNG.")
    parser.add_argument("--save-path", type=Path, default=OUTPUTS_DIR / "slice_prediction.png")
    parser.add_argument("--show", action="store_true", help="Open interactive matplotlib window.")
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    result = predict_single_slice(
        model_path=args.model,
        image_path=args.image,
        mask_path=args.mask,
        save_path=args.save_path,
        show=args.show,
    )
    print("Prediction summary:", result)
