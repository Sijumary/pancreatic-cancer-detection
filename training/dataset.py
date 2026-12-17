"""CT slice segmentation Dataset with patient-split filtering, 2.5D support, and safe binarization."""

from __future__ import annotations

import csv
import random
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def load_slice_and_mask_arrays(
    img_path: Path,
    mask_path: Path,
    in_channels: int = 3,
    multiclass: bool = False,
    target_size: Optional[Tuple[int, int]] = None,
    augment: bool = False,
    rng: Optional[random.Random] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read image and mask PNGs as clean NumPy arrays `(C, H, W)` and `(1, H, W)` (or `(H, W)` multiclass).

    Guarantees:
    - Fixes the v1 `mask / 255.0` bug: any positive mask pixel (`> 0`, including legacy `1` or `2` masks)
      maps cleanly to `1.0` in binary mode!
    - Supports both 2.5D 3-channel slabs (`in_channels=3`) and 2D grayscale (`in_channels=1`),
      automatically adapting legacy 1-channel or new 3-channel PNGs.
    - Applies anatomy-preserving medical augmentations (gentle rotation/scale/shift + intensity jitter,
      without horizontal flips that invert abdominal situs).
    """
    if in_channels not in (1, 3):
        raise ValueError(f"in_channels must be 1 or 3, got {in_channels}.")

    raw_img = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if raw_img is None:
        raise FileNotFoundError(f"Failed to read image slice: {img_path}")

    raw_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if raw_mask is None:
        raise FileNotFoundError(f"Failed to read mask slice: {mask_path}")

    # Harmonize channels between 2D grayscale (H, W) and 2.5D 3-slice (H, W, 3)
    if raw_img.ndim == 2:
        img_hwc = raw_img[:, :, None] if in_channels == 1 else np.repeat(raw_img[:, :, None], 3, axis=2)
    elif raw_img.ndim == 3:
        if raw_img.shape[2] == 4:
            raw_img = raw_img[:, :, :3]
        if in_channels == 1:
            center_ch = raw_img.shape[2] // 2
            img_hwc = raw_img[:, :, center_ch : center_ch + 1]
        else:
            img_hwc = raw_img[:, :, :3]
    else:
        raise ValueError(f"Unexpected image shape {raw_img.shape} in {img_path}")

    if target_size is not None and (img_hwc.shape[0], img_hwc.shape[1]) != target_size:
        h, w = target_size
        resized = cv2.resize(img_hwc, (w, h), interpolation=cv2.INTER_LINEAR)
        img_hwc = resized[:, :, None] if resized.ndim == 2 else resized
        raw_mask = cv2.resize(raw_mask, (w, h), interpolation=cv2.INTER_NEAREST)

    img_float = img_hwc.astype(np.float32) / 255.0

    if augment:
        rng = rng or random
        h, w = img_float.shape[:2]
        # Gentle affine rotation (±12 deg), scale (0.92-1.08), and translation (±4%)
        angle = rng.uniform(-12.0, 12.0)
        scale = rng.uniform(0.92, 1.08)
        tx = rng.uniform(-0.04, 0.04) * w
        ty = rng.uniform(-0.04, 0.04) * h
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, scale)
        mat[0, 2] += tx
        mat[1, 2] += ty

        warped = cv2.warpAffine(
            img_float,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0.0,
        )
        img_float = warped[:, :, None] if warped.ndim == 2 else warped
        raw_mask = cv2.warpAffine(
            raw_mask,
            mat,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

        # Mild contrast/brightness jitter & Gaussian noise
        contrast = rng.uniform(0.90, 1.10)
        brightness = rng.uniform(-0.04, 0.04)
        noise_std = rng.uniform(0.0, 0.015)
        noise = np.random.normal(0.0, noise_std, size=img_float.shape).astype(np.float32) if noise_std > 0 else 0.0
        img_float = np.clip(img_float * contrast + brightness + noise, 0.0, 1.0)

    # Convert (H, W, C) -> (C, H, W)
    img_chw = np.transpose(img_float, (2, 0, 1)).astype(np.float32)

    if multiclass:
        # Preserve integer class IDs {0, 1, 2}; if binary 255 mask was passed, map >2 to 1
        clean_mask = np.where(raw_mask > 2, 1, raw_mask).astype(np.int64)
        return img_chw, clean_mask

    # Binary mode: ANY positive value (1, 2, or 255) becomes 1.0, fixing the 1/255 bug!
    binary_mask = (raw_mask > 0).astype(np.float32)[None, :, :]
    return img_chw, binary_mask


def discover_dataset_filenames(
    image_dir: Path,
    mask_dir: Path,
    manifest_csv: Optional[Path] = None,
    split: Optional[str] = None,
) -> List[str]:
    """Resolve valid paired slice filenames, optionally filtered by patient-level split in `manifest.csv`."""
    image_dir = Path(image_dir)
    mask_dir = Path(mask_dir)

    if manifest_csv is not None and Path(manifest_csv).exists():
        filenames: List[str] = []
        with Path(manifest_csv).open("r", encoding="utf-8") as fp:
            reader = csv.DictReader(fp)
            for row in reader:
                if split is not None and row.get("split") != split:
                    continue
                fname = row["filename"]
                if (image_dir / fname).exists() and (mask_dir / fname).exists():
                    filenames.append(fname)
        return filenames

    if not image_dir.exists():
        return []

    valid_exts = (".png", ".jpg", ".jpeg")
    all_files = sorted(
        f.name
        for f in image_dir.iterdir()
        if f.is_file()
        and not f.name.startswith(".")
        and not f.name.startswith("._")
        and f.name.lower().endswith(valid_exts)
        and (mask_dir / f.name).exists()
    )

    if split is None or not all_files:
        return all_files

    # Deterministic contiguous block fallback split when legacy dataset lacks patient manifest
    # (contiguous blocks reduce adjacent-slice leakage compared to random slice shuffling).
    n = len(all_files)
    train_end = max(1, int(round(n * 0.80)))
    val_end = min(n, max(train_end, int(round(n * 0.90))))
    if split == "train":
        return all_files[:train_end]
    if split == "val":
        return all_files[train_end:val_end] if val_end > train_end else all_files[train_end:]
    if split == "test":
        return all_files[val_end:]
    raise ValueError(f"Unknown split '{split}'. Expected 'train', 'val', 'test', or None.")


class CTSegmentationDataset:
    """PyTorch-compatible Dataset for 2.5D / 2D CT segmentation."""

    def __init__(
        self,
        image_dir: str | Path,
        mask_dir: str | Path,
        manifest_csv: Optional[str | Path] = None,
        split: Optional[str] = None,
        in_channels: int = 3,
        multiclass: bool = False,
        target_size: Optional[Tuple[int, int]] = None,
        augment: bool = False,
    ) -> None:
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.manifest_csv = Path(manifest_csv) if manifest_csv is not None else None
        self.split = split
        self.in_channels = in_channels
        self.multiclass = multiclass
        self.target_size = target_size
        self.augment = augment

        self.images = discover_dataset_filenames(
            image_dir=self.image_dir,
            mask_dir=self.mask_dir,
            manifest_csv=self.manifest_csv,
            split=self.split,
        )

    def __len__(self) -> int:
        return len(self.images)

    def get_numpy_item(self, idx: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return `(image_chw, mask)` as NumPy arrays without requiring PyTorch."""
        fname = self.images[idx]
        return load_slice_and_mask_arrays(
            img_path=self.image_dir / fname,
            mask_path=self.mask_dir / fname,
            in_channels=self.in_channels,
            multiclass=self.multiclass,
            target_size=self.target_size,
            augment=self.augment,
        )

    def __getitem__(self, idx: int):
        import torch

        img_chw, mask_arr = self.get_numpy_item(idx)
        img_tensor = torch.from_numpy(img_chw).float()
        if self.multiclass:
            mask_tensor = torch.from_numpy(mask_arr).long()
        else:
            mask_tensor = torch.from_numpy(mask_arr).float()
        return img_tensor, mask_tensor


class PancreasDataset(CTSegmentationDataset):
    """Backwards-compatible pancreas segmentation dataset wrapper."""

    pass
