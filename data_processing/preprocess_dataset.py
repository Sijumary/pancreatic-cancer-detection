"""Preprocess 3D CT NIfTI volumes into leakage-free, HU-windowed 2.5D/2D slices.

Fixes applied compared to v1:
1. Fixed-range abdominal soft-tissue Hounsfield Unit windowing [-100, 240] instead of per-slice min-max.
2. Proper binary pancreas mask scaling (`(mask > 0) * 255` uint8) eliminating the `1/255` target corruption bug,
   plus multi-class (`0`: background, `1`: pancreas, `2`: tumor) mask export.
3. 2.5D 3-slice context (`[z-1, z, z+1]` saved as 3-channel PNG) for z-axis continuity and native ImageNet RGB weights.
4. Patient-ID-prefixed slice filenames (`{patient_id}_z{z:03d}.png`) + deterministic patient-level train/val/test splits.
5. Sampled negative background slices (`--neg-ratio`, default 0.25) to reduce full-volume false positives.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path
from typing import Dict, List

import cv2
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
    PANCREAS_IMAGES_DIR,
    PANCREAS_MASKS_DIR,
    RAW_IMAGES_DIR,
    RAW_LABELS_DIR,
    SPLITS_JSON,
    create_patient_splits,
    extract_2_5d_slab,
    extract_patient_id,
    list_valid_nifti_files,
    save_patient_splits,
    seed_everything,
    window_and_normalize_hu,
)


def preprocess_volume_array(
    img_vol: np.ndarray,
    mask_vol: np.ndarray,
    patient_id: str,
    split: str,
    out_image_dir: Path,
    out_mask_dir: Path,
    out_multiclass_dir: Path | None = None,
    target_mode: str = "pancreas",
    hu_min: float = DEFAULT_HU_MIN,
    hu_max: float = DEFAULT_HU_MAX,
    context_slices: int = 1,
    neg_ratio: float = 0.25,
    rng: random.Random | None = None,
) -> List[Dict[str, object]]:
    """Slice one 3D CT + label volume and write PNGs + manifest records.

    Args:
        img_vol: 3D CT volume in Hounsfield Units, shape (H, W, D).
        mask_vol: 3D ground-truth mask (`0`: background, `1`: pancreas, `2`: tumor).
        patient_id: Unique volume identifier (e.g. 'pancreas_001').
        split: Dataset partition ('train', 'val', or 'test').
        out_image_dir: Output folder for slice PNGs.
        out_mask_dir: Output folder for binary mask PNGs (`0` or `255`).
        out_multiclass_dir: Optional output folder for raw class masks (`0`, `1`, `2`).
        target_mode: 'pancreas' (`mask > 0` is positive) or 'tumor' (`mask == 2` is positive).
        hu_min: Lower Hounsfield Unit window bound.
        hu_max: Upper Hounsfield Unit window bound.
        context_slices: `1` for 2.5D 3-channel `[z-1, z, z+1]`, `0` for 2D 1-channel.
        neg_ratio: Ratio of negative slices to retain relative to positive slices (0.0 disables negatives).
        rng: Deterministic Random instance for negative slice sampling.
    """
    if img_vol.shape != mask_vol.shape:
        raise ValueError(
            f"Image/mask shape mismatch for {patient_id}: {img_vol.shape} vs {mask_vol.shape}"
        )
    if target_mode not in ("pancreas", "tumor"):
        raise ValueError(f"Unsupported target_mode '{target_mode}'. Expected 'pancreas' or 'tumor'.")

    rng = rng or random.Random(DEFAULT_SEED)
    norm_vol = window_and_normalize_hu(img_vol, hu_min=hu_min, hu_max=hu_max)
    uint8_vol = np.round(norm_vol * 255.0).astype(np.uint8)
    int_mask_vol = np.rint(mask_vol).astype(np.uint8)

    depth = img_vol.shape[2]
    positive_indices: List[int] = []
    negative_indices: List[int] = []

    for z in range(depth):
        label_slice = int_mask_vol[:, :, z]
        is_pos = bool(np.any(label_slice > 0)) if target_mode == "pancreas" else bool(np.any(label_slice == 2))
        if is_pos:
            positive_indices.append(z)
        else:
            negative_indices.append(z)

    # Sample negative slices deterministically to combat positive-only training bias
    n_neg_keep = int(round(len(positive_indices) * max(0.0, neg_ratio)))
    if n_neg_keep > 0 and negative_indices:
        sampled_neg = rng.sample(negative_indices, k=min(n_neg_keep, len(negative_indices)))
    else:
        sampled_neg = []

    selected_indices = sorted(positive_indices + sampled_neg)
    records: List[Dict[str, object]] = []

    out_image_dir.mkdir(parents=True, exist_ok=True)
    out_mask_dir.mkdir(parents=True, exist_ok=True)
    if out_multiclass_dir is not None:
        out_multiclass_dir.mkdir(parents=True, exist_ok=True)

    for z in selected_indices:
        slab = extract_2_5d_slab(uint8_vol, z_idx=z, context_slices=context_slices)
        # Note: OpenCV writes 3-channel arrays as (B, G, R) and reads them back in the identical
        # channel order with cv2.IMREAD_COLOR, preserving [z-1, z, z+1].
        if slab.ndim == 3 and slab.shape[2] not in (1, 3):
            raise ValueError(
                "PNG export supports context_slices=0 (1 channel) or context_slices=1 (3 channels)."
            )

        label_slice = int_mask_vol[:, :, z]
        if target_mode == "pancreas":
            binary_mask = ((label_slice > 0).astype(np.uint8)) * 255
        else:
            binary_mask = ((label_slice == 2).astype(np.uint8)) * 255

        slice_filename = f"{patient_id}_z{z:03d}.png"
        cv2.imwrite(str(out_image_dir / slice_filename), slab)
        cv2.imwrite(str(out_mask_dir / slice_filename), binary_mask)

        if out_multiclass_dir is not None:
            multiclass_mask = np.clip(label_slice, 0, 2).astype(np.uint8)
            cv2.imwrite(str(out_multiclass_dir / slice_filename), multiclass_mask)

        records.append(
            {
                "filename": slice_filename,
                "patient_id": patient_id,
                "slice_idx": z,
                "split": split,
                "has_pancreas": int(np.any(label_slice > 0)),
                "has_tumor": int(np.any(label_slice == 2)),
            }
        )

    return records


def run_preprocessing(
    image_dir: Path = RAW_IMAGES_DIR,
    label_dir: Path = RAW_LABELS_DIR,
    out_image_dir: Path = PANCREAS_IMAGES_DIR,
    out_mask_dir: Path = PANCREAS_MASKS_DIR,
    out_multiclass_dir: Path | None = MULTICLASS_MASKS_DIR,
    manifest_path: Path = MANIFEST_CSV,
    splits_path: Path = SPLITS_JSON,
    target_mode: str = "pancreas",
    hu_min: float = DEFAULT_HU_MIN,
    hu_max: float = DEFAULT_HU_MAX,
    context_slices: int = 1,
    neg_ratio: float = 0.25,
    seed: int = DEFAULT_SEED,
) -> List[Dict[str, object]]:
    """Preprocess an entire NIfTI directory with patient-level splits and manifest tracking."""
    import nibabel as nib

    seed_everything(seed)
    rng = random.Random(seed)

    nifti_files = list_valid_nifti_files(image_dir)
    if not nifti_files:
        raise FileNotFoundError(
            f"No valid .nii/.nii.gz scans found in '{image_dir}'. "
            "Place MSD Task07_Pancreas data under data/Task07_Pancreas/ or pass --image-dir."
        )

    paired_files = [f for f in nifti_files if (label_dir / f).exists()]
    if not paired_files:
        raise FileNotFoundError(f"No matching ground-truth masks found in '{label_dir}'.")

    patient_to_file = {extract_patient_id(f): f for f in paired_files}
    splits = create_patient_splits(patient_to_file.keys(), seed=seed)
    save_patient_splits(splits, splits_path)

    patient_to_split: Dict[str, str] = {}
    for split_name, pids in splits.items():
        for pid in pids:
            patient_to_split[pid] = split_name

    all_records: List[Dict[str, object]] = []

    for pid, filename in sorted(patient_to_file.items()):
        image_path = image_dir / filename
        mask_path = label_dir / filename
        print(f"[{patient_to_split[pid].upper()}] Processing {filename} -> patient '{pid}'...")

        try:
            img_vol = nib.load(str(image_path)).get_fdata()
            mask_vol = nib.load(str(mask_path)).get_fdata()
        except Exception as exc:
            print(f"Skipping unreadable NIfTI '{filename}': {exc}")
            continue

        records = preprocess_volume_array(
            img_vol=img_vol,
            mask_vol=mask_vol,
            patient_id=pid,
            split=patient_to_split[pid],
            out_image_dir=out_image_dir,
            out_mask_dir=out_mask_dir,
            out_multiclass_dir=out_multiclass_dir,
            target_mode=target_mode,
            hu_min=hu_min,
            hu_max=hu_max,
            context_slices=context_slices,
            neg_ratio=neg_ratio,
            rng=rng,
        )
        all_records.extend(records)

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["filename", "patient_id", "slice_idx", "split", "has_pancreas", "has_tumor"]
    with manifest_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    print(
        f"Saved {len(all_records)} slices across {len(patient_to_file)} patients.\n"
        f"  Manifest: {manifest_path}\n"
        f"  Splits:   {splits_path}"
    )
    return all_records


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Preprocess 3D CT NIfTI scans into HU-windowed 2.5D/2D slices with patient splits."
    )
    parser.add_argument("--image-dir", type=Path, default=RAW_IMAGES_DIR, help="Input NIfTI imagesTr path.")
    parser.add_argument("--label-dir", type=Path, default=RAW_LABELS_DIR, help="Input NIfTI labelsTr path.")
    parser.add_argument("--out-images", type=Path, default=PANCREAS_IMAGES_DIR, help="Output slice PNG folder.")
    parser.add_argument("--out-masks", type=Path, default=PANCREAS_MASKS_DIR, help="Output binary mask folder.")
    parser.add_argument(
        "--out-multiclass",
        type=Path,
        default=MULTICLASS_MASKS_DIR,
        help="Output 3-class mask folder (0=BG, 1=pancreas, 2=tumor).",
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST_CSV, help="Output CSV slice manifest.")
    parser.add_argument("--splits", type=Path, default=SPLITS_JSON, help="Output patient splits JSON.")
    parser.add_argument("--hu-min", type=float, default=DEFAULT_HU_MIN, help="Lower HU window bound.")
    parser.add_argument("--hu-max", type=float, default=DEFAULT_HU_MAX, help="Upper HU window bound.")
    parser.add_argument(
        "--context-slices",
        type=int,
        choices=[0, 1],
        default=1,
        help="1 for 2.5D 3-slice slab [z-1, z, z+1], 0 for single 2D slice.",
    )
    parser.add_argument(
        "--neg-ratio",
        type=float,
        default=0.25,
        help="Negative-to-positive slice sampling ratio per volume.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed.")
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    run_preprocessing(
        image_dir=args.image_dir,
        label_dir=args.label_dir,
        out_image_dir=args.out_images,
        out_mask_dir=args.out_masks,
        out_multiclass_dir=args.out_multiclass,
        manifest_path=args.manifest,
        splits_path=args.splits,
        target_mode="pancreas",
        hu_min=args.hu_min,
        hu_max=args.hu_max,
        context_slices=args.context_slices,
        neg_ratio=args.neg_ratio,
        seed=args.seed,
    )
