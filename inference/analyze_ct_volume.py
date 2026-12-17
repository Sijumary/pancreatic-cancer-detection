"""Full 3D CT volume inference: pancreas + tumor segmentation, physical volumetry, and NIfTI export.

Fixes applied compared to v1:
- Uses fixed abdominal HU windowing [-100, 240] instead of per-slice min-max normalization.
- Supports 2.5D 3-slice context (`in_channels=3`), legacy 2D (`in_channels=1`), and unified 3-class U-Nets.
- Computes true physical volume (mm³ and mL) from NIfTI header voxel spacing (`header.get_zooms()`).
- Preserves original NIfTI `affine` and `header` when exporting 3D masks so masks align in 3D Slicer & PyRadiomics.
"""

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
    DEFAULT_HU_MAX,
    DEFAULT_HU_MIN,
    LEGACY_PANCREAS_MODEL_PATH,
    LEGACY_TUMOR_MODEL_PATH,
    MULTICLASS_MODEL_PATH,
    OUTPUTS_DIR,
    PANCREAS_MODEL_PATH,
    RAW_IMAGES_DIR,
    TUMOR_MODEL_PATH,
    extract_2_5d_slab,
    list_valid_nifti_files,
    resolve_model_path,
    window_and_normalize_hu,
)
from training.predict import load_unet_checkpoint


def compute_physical_volume(
    binary_mask: np.ndarray,
    voxel_spacing_mm: Tuple[float, float, float],
) -> Dict[str, float]:
    """Calculate voxel count, physical volume in mm³, and volume in mL (cm³)."""
    dx, dy, dz = (float(abs(voxel_spacing_mm[0])), float(abs(voxel_spacing_mm[1])), float(abs(voxel_spacing_mm[2])))
    voxel_vol_mm3 = dx * dy * dz
    voxel_count = int(np.sum(binary_mask > 0))
    vol_mm3 = voxel_count * voxel_vol_mm3
    vol_ml = vol_mm3 / 1000.0
    return {
        "voxel_count": voxel_count,
        "voxel_volume_mm3": round(voxel_vol_mm3, 4),
        "volume_mm3": round(vol_mm3, 2),
        "volume_ml": round(vol_ml, 3),
    }


def _infer_slice_prob(
    model: Any,
    meta: Dict[str, Any],
    norm_vol: np.ndarray,
    z_idx: int,
    device: Any,
) -> np.ndarray:
    """Run single-slice forward pass handling 2D/2.5D channels and optional resize."""
    import torch

    in_channels = int(meta.get("in_channels", 3))
    target_size = meta.get("target_size")
    orig_h, orig_w = norm_vol.shape[0], norm_vol.shape[1]

    if in_channels == 3:
        slab_hwc = extract_2_5d_slab(norm_vol, z_idx=z_idx, context_slices=1)
    else:
        slab_hwc = norm_vol[:, :, z_idx : z_idx + 1]

    if target_size and (orig_h, orig_w) != tuple(target_size):
        th, tw = target_size
        resized = cv2.resize(slab_hwc, (tw, th), interpolation=cv2.INTER_LINEAR)
        slab_hwc = resized[:, :, None] if resized.ndim == 2 else resized

    chw = np.transpose(slab_hwc, (2, 0, 1))
    tensor = torch.from_numpy(chw).unsqueeze(0).float().to(device)

    with torch.no_grad():
        logits = model(tensor)
        if int(meta.get("classes", 1)) > 1:
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()  # (C, H, W)
            if (probs.shape[1], probs.shape[2]) != (orig_h, orig_w):
                probs = np.stack(
                    [cv2.resize(probs[c], (orig_w, orig_h), interpolation=cv2.INTER_LINEAR) for c in range(probs.shape[0])],
                    axis=0,
                )
            return probs
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy()
        if (prob.shape[0], prob.shape[1]) != (orig_h, orig_w):
            prob = cv2.resize(prob, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        return prob


def postprocess_3d_masks(
    pancreas_prob: np.ndarray,
    tumor_prob: np.ndarray,
    threshold: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Threshold, clean isolated 2D speckles, dilate pancreas ROI slightly, and build 3-class mask."""
    pancreas_bin = (pancreas_prob >= threshold).astype(np.uint8)
    tumor_raw_bin = (tumor_prob >= threshold).astype(np.uint8)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    kernel_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    cleaned_pancreas = np.zeros_like(pancreas_bin)
    cleaned_tumor = np.zeros_like(tumor_raw_bin)

    for z in range(pancreas_bin.shape[2]):
        p_slice = cv2.morphologyEx(pancreas_bin[:, :, z], cv2.MORPH_OPEN, kernel_open)
        p_roi = cv2.dilate(p_slice, kernel_dilate, iterations=1)
        t_slice = cv2.morphologyEx(tumor_raw_bin[:, :, z], cv2.MORPH_OPEN, kernel_open)

        # Restrict tumor detections to the dilated pancreas anatomical neighborhood
        if np.any(pancreas_bin):
            t_slice = (t_slice & (p_roi > 0)).astype(np.uint8)

        cleaned_pancreas[:, :, z] = np.maximum(p_slice, t_slice)
        cleaned_tumor[:, :, z] = t_slice

    # 3-class label volume matching MSD Task07 convention: 0=BG, 1=pancreas, 2=tumor
    multiclass_vol = cleaned_pancreas.copy()
    multiclass_vol[cleaned_tumor > 0] = 2
    return cleaned_pancreas, cleaned_tumor, multiclass_vol


def analyze_ct_volume(
    ct_path: Path,
    pancreas_model_path: Optional[Path] = None,
    tumor_model_path: Optional[Path] = None,
    multiclass_model_path: Optional[Path] = None,
    output_dir: Path = OUTPUTS_DIR,
    threshold: float = 0.5,
    hu_min: float = DEFAULT_HU_MIN,
    hu_max: float = DEFAULT_HU_MAX,
    save_plot: bool = True,
    show_plot: bool = False,
    show_3d: bool = False,
) -> Dict[str, Any]:
    """Segment pancreas and tumor across a 3D CT NIfTI scan and export aligned NIfTI masks."""
    import nibabel as nib
    import torch

    if not Path(ct_path).exists():
        raise FileNotFoundError(f"Input CT volume not found: '{ct_path}'")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ct_nii = nib.load(str(ct_path))
    ct_hu = ct_nii.get_fdata()
    spacing_mm = tuple(float(s) for s in ct_nii.header.get_zooms()[:3])
    norm_vol = window_and_normalize_hu(ct_hu, hu_min=hu_min, hu_max=hu_max)

    pancreas_prob_vol = np.zeros(ct_hu.shape, dtype=np.float32)
    tumor_prob_vol = np.zeros(ct_hu.shape, dtype=np.float32)

    mc_candidate = multiclass_model_path or MULTICLASS_MODEL_PATH
    if mc_candidate.exists() and pancreas_model_path is None and tumor_model_path is None:
        mc_model, mc_meta = load_unet_checkpoint(mc_candidate, device=device)
        print(f"Loaded unified 3-class U-Net from {mc_candidate}")
        for z in range(ct_hu.shape[2]):
            probs = _infer_slice_prob(mc_model, mc_meta, norm_vol, z, device)
            pancreas_prob_vol[:, :, z] = probs[1] + probs[2]
            tumor_prob_vol[:, :, z] = probs[2]
    else:
        p_ckpt = pancreas_model_path or resolve_model_path(PANCREAS_MODEL_PATH, LEGACY_PANCREAS_MODEL_PATH)
        t_ckpt = tumor_model_path or resolve_model_path(TUMOR_MODEL_PATH, LEGACY_TUMOR_MODEL_PATH)
        pancreas_model, p_meta = load_unet_checkpoint(p_ckpt, device=device)
        tumor_model, t_meta = load_unet_checkpoint(t_ckpt, device=device)
        print(f"Loaded pancreas U-Net ({p_ckpt.name}) and tumor U-Net ({t_ckpt.name}) on {device}")

        for z in range(ct_hu.shape[2]):
            pancreas_prob_vol[:, :, z] = _infer_slice_prob(pancreas_model, p_meta, norm_vol, z, device)
            tumor_prob_vol[:, :, z] = _infer_slice_prob(tumor_model, t_meta, norm_vol, z, device)

    pancreas_bin, tumor_bin, multiclass_vol = postprocess_3d_masks(
        pancreas_prob_vol, tumor_prob_vol, threshold=threshold
    )

    pancreas_stats = compute_physical_volume(pancreas_bin, spacing_mm)
    tumor_stats = compute_physical_volume(tumor_bin, spacing_mm)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Preserve input CT affine and spatial header metadata so exported masks align 1:1
    mask_header = ct_nii.header.copy()
    mask_header.set_data_dtype(np.uint8)

    pancreas_out = output_dir / "pancreas_prediction.nii.gz"
    tumor_out = output_dir / "tumor_prediction.nii.gz"
    multiclass_out = output_dir / "multiclass_prediction.nii.gz"

    nib.save(nib.Nifti1Image(pancreas_bin, ct_nii.affine, mask_header), str(pancreas_out))
    nib.save(nib.Nifti1Image(tumor_bin, ct_nii.affine, mask_header), str(tumor_out))
    nib.save(nib.Nifti1Image(multiclass_vol, ct_nii.affine, mask_header), str(multiclass_out))

    print(f"CT Shape: {ct_hu.shape} | Voxel Spacing (mm): {spacing_mm}")
    print(f"Pancreas Volume: {pancreas_stats['volume_ml']:.2f} mL ({pancreas_stats['voxel_count']} voxels)")
    print(f"Tumor Volume:    {tumor_stats['volume_ml']:.2f} mL ({tumor_stats['voxel_count']} voxels)")
    print(f"Saved aligned 3D NIfTI masks to: {output_dir}")

    # Pick slice with maximum tumor (or pancreas, or middle fallback) for informative visualization
    if np.any(tumor_bin):
        best_z = int(np.argmax(np.sum(tumor_bin, axis=(0, 1))))
    elif np.any(pancreas_bin):
        best_z = int(np.argmax(np.sum(pancreas_bin, axis=(0, 1))))
    else:
        best_z = ct_hu.shape[2] // 2

    plot_path = output_dir / "volume_analysis.png"
    if save_plot or show_plot:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(13, 4.3))
        ct_slice = norm_vol[:, :, best_z]

        axes[0].set_title(f"CT Slice z={best_z} (HU Windowed)")
        axes[0].imshow(ct_slice, cmap="gray")
        axes[0].axis("off")

        axes[1].set_title("Tumor Probability")
        axes[1].imshow(tumor_prob_vol[:, :, best_z], cmap="magma", vmin=0.0, vmax=1.0)
        axes[1].axis("off")

        axes[2].set_title(f"Overlay (Tumor={tumor_stats['volume_ml']:.2f} mL)")
        axes[2].imshow(ct_slice, cmap="gray")
        p_overlay = np.ma.masked_where(pancreas_bin[:, :, best_z] == 0, pancreas_bin[:, :, best_z])
        t_overlay = np.ma.masked_where(tumor_bin[:, :, best_z] == 0, tumor_bin[:, :, best_z])
        axes[2].imshow(p_overlay, cmap="winter", alpha=0.35)
        axes[2].imshow(t_overlay, cmap="autumn", alpha=0.65)
        axes[2].axis("off")

        plt.tight_layout()
        if save_plot:
            plt.savefig(str(plot_path), dpi=150)
            print(f"Saved visualization to {plot_path}")
        if show_plot:
            plt.show()
        plt.close(fig)

    if show_3d:
        try:
            from vedo import Volume

            Volume(multiclass_vol).show()
        except ImportError:
            print("Optional package 'vedo' not installed. Install with: pip install vedo")

    return {
        "ct_path": str(ct_path),
        "spacing_mm": spacing_mm,
        "pancreas_stats": pancreas_stats,
        "tumor_stats": tumor_stats,
        "pancreas_mask_path": str(pancreas_out),
        "tumor_mask_path": str(tumor_out),
        "multiclass_mask_path": str(multiclass_out),
        "representative_slice": best_z,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run 3D pancreas + tumor segmentation and volumetry on a CT scan.")
    parser.add_argument("--ct", type=Path, default=None, help="Path to input CT .nii.gz volume.")
    parser.add_argument("--pancreas-model", type=Path, default=None)
    parser.add_argument("--tumor-model", type=Path, default=None)
    parser.add_argument("--multiclass-model", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--show", action="store_true", help="Display interactive matplotlib plot.")
    parser.add_argument("--show-3d", action="store_true", help="Launch optional 3D vedo volume viewer.")
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    ct_file = args.ct
    if ct_file is None:
        candidates = list_valid_nifti_files(RAW_IMAGES_DIR)
        if not candidates:
            raise FileNotFoundError(f"No CT scans found in '{RAW_IMAGES_DIR}'. Pass --ct <path.nii.gz>.")
        ct_file = RAW_IMAGES_DIR / candidates[0]

    analyze_ct_volume(
        ct_path=ct_file,
        pancreas_model_path=args.pancreas_model,
        tumor_model_path=args.tumor_model,
        multiclass_model_path=args.multiclass_model,
        output_dir=args.output_dir,
        threshold=args.threshold,
        show_plot=args.show,
        show_3d=args.show_3d,
    )
