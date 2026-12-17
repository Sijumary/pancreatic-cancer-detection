"""Inspect a 3D CT NIfTI volume, print voxel spacing & HU statistics, and save a middle-slice preview."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import OUTPUTS_DIR, RAW_IMAGES_DIR, list_valid_nifti_files, window_and_normalize_hu


def inspect_nifti_volume(nifti_path: Path, save_path: Path = OUTPUTS_DIR / "ct_preview.png", show: bool = False) -> None:
    import matplotlib.pyplot as plt
    import nibabel as nib
    import numpy as np

    nii = nib.load(str(nifti_path))
    data = nii.get_fdata()
    zooms = nii.header.get_zooms()[:3]

    print(f"File:          {nifti_path}")
    print(f"Shape (X,Y,Z): {data.shape}")
    print(f"Spacing (mm):  ({zooms[0]:.3f}, {zooms[1]:.3f}, {zooms[2]:.3f})")
    print(f"HU Min / Max:  {np.min(data):.1f} / {np.max(data):.1f}")

    slice_idx = data.shape[2] // 2
    windowed = window_and_normalize_hu(data[:, :, slice_idx])

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    axes[0].imshow(data[:, :, slice_idx].T, cmap="gray", origin="lower")
    axes[0].set_title(f"Raw HU (z={slice_idx})")
    axes[0].axis("off")

    axes[1].imshow(windowed.T, cmap="gray", origin="lower")
    axes[1].set_title("Abdominal Window [-100, 240] HU")
    axes[1].axis("off")

    plt.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(save_path), dpi=150)
    print(f"Saved CT preview to {save_path}")
    if show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect a 3D CT NIfTI volume and preview HU windowing.")
    parser.add_argument("--ct", type=Path, default=None, help="Path to .nii/.nii.gz scan.")
    parser.add_argument("--save-path", type=Path, default=OUTPUTS_DIR / "ct_preview.png")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    ct_path = args.ct
    if ct_path is None:
        files = list_valid_nifti_files(RAW_IMAGES_DIR)
        if not files:
            raise FileNotFoundError(f"No NIfTI volumes found in '{RAW_IMAGES_DIR}'. Pass --ct <path.nii.gz>.")
        ct_path = RAW_IMAGES_DIR / files[0]

    inspect_nifti_volume(ct_path, save_path=args.save_path, show=args.show)
