"""3D CT Radiomics feature extraction supporting PyRadiomics + pure-NumPy 3D fallback.

Fixes applied compared to v1:
- Eliminates hardcoded `C:\\Users\\sijum\\OneDrive\\...` paths.
- Standardizes extraction via `radiomics_params.yaml` (1x1x1 mm resampling, binWidth=25) when PyRadiomics is installed,
  and provides a pure-NumPy 3D shape + first-order + GLCM extractor fallback (compatible with Python 3.12+ without C compilers).
- Solves the MSD Task07 single-class limitation:
  1. Automatically ingests external normal control scans from `data/Healthy_Controls/` (`label = 0`) alongside
     Task07 PDAC scans (`label = 1`).
  2. When no external control cohort is present, supports `--derive-parenchyma-controls` to extract paired
     non-tumorous pancreatic parenchyma ROIs (`mask == 1` -> `label = 0`) vs tumor mass ROIs (`mask == 2` -> `label = 1`)
     tagged with `patient_id` for leakage-free `GroupKFold` training.
- Supports extracting features from *predicted* NIfTI masks at inference time (not just ground-truth labels).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    HEALTHY_CONTROLS_DIR,
    RADIOMICS_CSV,
    RADIOMICS_PARAMS_YAML,
    RAW_IMAGES_DIR,
    RAW_LABELS_DIR,
    extract_patient_id,
    list_valid_nifti_files,
)


def compute_numpy_radiomics_features(
    ct_volume: np.ndarray,
    mask_volume: np.ndarray,
    roi_label: Optional[int] = None,
    spacing_mm: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    bin_width: float = 25.0,
) -> Dict[str, float]:
    """Pure-NumPy 3D shape, first-order HU intensity, and GLCM texture extractor.

    Produces standard `original_*` feature keys matching PyRadiomics naming conventions so
    downstream XGBoost and immunotherapy modules work identically with or without PyRadiomics C-extensions.
    """
    if ct_volume.shape != mask_volume.shape:
        raise ValueError(f"CT shape {ct_volume.shape} != mask shape {mask_volume.shape}")

    int_mask = np.rint(mask_volume).astype(np.int32)
    roi = (int_mask > 0) if roi_label is None else (int_mask == roi_label)
    voxel_count = int(np.sum(roi))
    if voxel_count < 4:
        return {}

    # Soft-tissue HU clamping [-150, 300] matching radiomics_params.yaml resegmentRange
    hu_vals = np.clip(ct_volume[roi].astype(np.float64), -150.0, 300.0)
    dx, dy, dz = (float(abs(spacing_mm[0])), float(abs(spacing_mm[1])), float(abs(spacing_mm[2])))
    voxel_vol = dx * dy * dz
    volume_mm3 = voxel_count * voxel_vol

    # --- 1. First-Order Statistics ---
    mean_val = float(np.mean(hu_vals))
    std_val = float(np.std(hu_vals)) + 1e-8
    median_val = float(np.median(hu_vals))
    p10, p25, p75, p90 = [float(x) for x in np.percentile(hu_vals, [10, 25, 75, 90])]
    iqr = p75 - p25
    skewness = float(np.mean(((hu_vals - mean_val) / std_val) ** 3))
    kurtosis = float(np.mean(((hu_vals - mean_val) / std_val) ** 4))
    energy = float(np.sum(hu_vals ** 2))

    # Discretized histogram entropy (base 2, matching PyRadiomics)
    bins = np.floor((hu_vals - (-150.0)) / bin_width).astype(np.int32)
    n_bins = int(np.ceil(450.0 / bin_width)) + 1
    bins = np.clip(bins, 0, n_bins - 1)
    counts = np.bincount(bins, minlength=n_bins).astype(np.float64)
    probs = counts[counts > 0] / float(voxel_count)
    entropy = float(-np.sum(probs * np.log2(probs)))
    uniformity = float(np.sum(probs ** 2))

    # --- 2. 3D Shape Descriptors ---
    # Surface area via 6-neighborhood boundary faces weighted by physical face areas
    pad_roi = np.pad(roi, 1, mode="constant", constant_values=False)
    faces_x = np.sum(pad_roi[1:-1, 1:-1, 1:-1] ^ pad_roi[:-2, 1:-1, 1:-1]) + np.sum(
        pad_roi[1:-1, 1:-1, 1:-1] ^ pad_roi[2:, 1:-1, 1:-1]
    )
    faces_y = np.sum(pad_roi[1:-1, 1:-1, 1:-1] ^ pad_roi[1:-1, :-2, 1:-1]) + np.sum(
        pad_roi[1:-1, 1:-1, 1:-1] ^ pad_roi[1:-1, 2:, 1:-1]
    )
    faces_z = np.sum(pad_roi[1:-1, 1:-1, 1:-1] ^ pad_roi[1:-1, 1:-1, :-2]) + np.sum(
        pad_roi[1:-1, 1:-1, 1:-1] ^ pad_roi[1:-1, 1:-1, 2:]
    )
    # Each boundary transition is counted twice across interior faces except outer edges; divide by 2
    surface_area = float(0.5 * (faces_x * (dy * dz) + faces_y * (dx * dz) + faces_z * (dx * dy)))
    surface_area = max(surface_area, 1e-6)

    sphericity = float(((np.pi ** (1.0 / 3.0)) * ((6.0 * volume_mm3) ** (2.0 / 3.0))) / surface_area)
    sphericity = float(np.clip(sphericity, 0.0, 1.0))

    coords = np.argwhere(roi).astype(np.float64) * np.array([dx, dy, dz], dtype=np.float64)
    spans = np.ptp(coords, axis=0) + np.array([dx, dy, dz])
    max_3d_diameter = float(np.linalg.norm(spans))
    if coords.shape[0] >= 4:
        cov = np.cov(coords, rowvar=False)
        eigvals = np.sort(np.maximum(np.linalg.eigvalsh(cov), 1e-8))
        elongation = float(np.sqrt(eigvals[1] / eigvals[2]))
        flatness = float(np.sqrt(eigvals[0] / eigvals[2]))
    else:
        elongation = 1.0
        flatness = 1.0

    # --- 3. 3D Co-occurrence Texture (GLCM along X, Y, Z neighbors inside ROI) ---
    disc_vol = np.full(ct_volume.shape, -1, dtype=np.int32)
    disc_vol[roi] = bins
    glcm = np.zeros((n_bins, n_bins), dtype=np.float64)

    for s_a, s_b in (
        (disc_vol[:-1, :, :], disc_vol[1:, :, :]),
        (disc_vol[:, :-1, :], disc_vol[:, 1:, :]),
        (disc_vol[:, :, :-1], disc_vol[:, :, 1:]),
    ):
        valid = (s_a >= 0) & (s_b >= 0)
        if np.any(valid):
            a_idx = s_a[valid]
            b_idx = s_b[valid]
            np.add.at(glcm, (a_idx, b_idx), 1.0)
            np.add.at(glcm, (b_idx, a_idx), 1.0)

    total_pairs = float(np.sum(glcm))
    if total_pairs > 0:
        p_ij = glcm / total_pairs
        ii, jj = np.indices((n_bins, n_bins), dtype=np.float64)
        glcm_contrast = float(np.sum(((ii - jj) ** 2) * p_ij))
        glcm_homogeneity = float(np.sum(p_ij / (1.0 + np.abs(ii - jj))))
        glcm_energy = float(np.sum(p_ij ** 2))
        nz = p_ij[p_ij > 0]
        glcm_entropy = float(-np.sum(nz * np.log2(nz)))

        mu_i = float(np.sum(ii * p_ij))
        sigma_i = float(np.sqrt(np.sum(((ii - mu_i) ** 2) * p_ij)))
        if sigma_i > 1e-8:
            glcm_corr = float(np.sum((ii - mu_i) * (jj - mu_i) * p_ij) / (sigma_i ** 2))
        else:
            glcm_corr = 0.0
    else:
        glcm_contrast = 0.0
        glcm_homogeneity = 1.0
        glcm_energy = 1.0
        glcm_entropy = 0.0
        glcm_corr = 0.0

    return {
        "original_firstorder_Mean": round(mean_val, 5),
        "original_firstorder_StandardDeviation": round(std_val, 5),
        "original_firstorder_Median": round(median_val, 5),
        "original_firstorder_10Percentile": round(p10, 5),
        "original_firstorder_90Percentile": round(p90, 5),
        "original_firstorder_InterquartileRange": round(iqr, 5),
        "original_firstorder_Skewness": round(skewness, 5),
        "original_firstorder_Kurtosis": round(kurtosis, 5),
        "original_firstorder_Entropy": round(entropy, 5),
        "original_firstorder_Uniformity": round(uniformity, 5),
        "original_firstorder_Energy": round(energy, 3),
        "original_shape_VoxelVolume": round(volume_mm3, 3),
        "original_shape_SurfaceArea": round(surface_area, 3),
        "original_shape_Sphericity": round(sphericity, 5),
        "original_shape_Maximum3DDiameter": round(max_3d_diameter, 4),
        "original_shape_Elongation": round(elongation, 5),
        "original_shape_Flatness": round(flatness, 5),
        "original_glcm_Contrast": round(glcm_contrast, 5),
        "original_glcm_Correlation": round(glcm_corr, 5),
        "original_glcm_Idm": round(glcm_homogeneity, 5),
        "original_glcm_JointEnergy": round(glcm_energy, 5),
        "original_glcm_JointEntropy": round(glcm_entropy, 5),
    }


def extract_features_from_nifti_pair(
    image_path: Path,
    mask_path: Path,
    roi_label: Optional[int] = None,
    params_yaml: Path = RADIOMICS_PARAMS_YAML,
    prefer_pyradiomics: bool = True,
) -> Dict[str, float]:
    """Extract `original_*` radiomics features from a `(CT .nii.gz, mask .nii.gz)` file pair.

    Uses PyRadiomics with `radiomics_params.yaml` when installed; falls back transparently to
    `compute_numpy_radiomics_features` when PyRadiomics C-extensions are unavailable.
    """
    import nibabel as nib

    if prefer_pyradiomics:
        try:
            from radiomics import featureextractor

            extractor = (
                featureextractor.RadiomicsFeatureExtractor(str(params_yaml))
                if params_yaml.exists()
                else featureextractor.RadiomicsFeatureExtractor()
            )
            extractor.settings["additionalInfo"] = False
            if roi_label is not None:
                extractor.settings["label"] = int(roi_label)
                result = extractor.execute(str(image_path), str(mask_path))
            else:
                import SimpleITK as sitk

                img_sitk = sitk.ReadImage(str(image_path))
                mask_sitk = sitk.Cast(sitk.ReadImage(str(mask_path)) > 0, sitk.sitkUInt8)
                extractor.settings["label"] = 1
                result = extractor.execute(img_sitk, mask_sitk)

            features = {k: float(np.asarray(v).item()) for k, v in result.items() if k.startswith("original_")}
            if features:
                return features
        except ImportError:
            pass

    ct_nii = nib.load(str(image_path))
    ct_vol = ct_nii.get_fdata()
    mask_vol = nib.load(str(mask_path)).get_fdata()
    spacing = tuple(float(s) for s in ct_nii.header.get_zooms()[:3])
    return compute_numpy_radiomics_features(ct_vol, mask_vol, roi_label=roi_label, spacing_mm=spacing)


def run_cohort_extraction(
    cancer_image_dir: Path = RAW_IMAGES_DIR,
    cancer_mask_dir: Path = RAW_LABELS_DIR,
    healthy_dir: Path = HEALTHY_CONTROLS_DIR,
    output_csv: Path = RADIOMICS_CSV,
    derive_parenchyma_controls: bool = True,
    prefer_pyradiomics: bool = True,
) -> pd.DataFrame:
    """Extract a labeled radiomics feature table across cancer and healthy/parenchyma control ROIs."""
    cancer_files = list_valid_nifti_files(cancer_image_dir)
    if not cancer_files:
        raise FileNotFoundError(
            f"No CT scans found in '{cancer_image_dir}'. Place Task07_Pancreas scans there or pass --image-dir."
        )

    healthy_img_dir = healthy_dir / "images"
    healthy_mask_dir = healthy_dir / "masks"
    healthy_files = list_valid_nifti_files(healthy_img_dir) if healthy_img_dir.exists() else []
    has_external_controls = len(healthy_files) > 0

    rows: List[Dict[str, object]] = []

    for fname in cancer_files:
        img_path = cancer_image_dir / fname
        mask_path = cancer_mask_dir / fname
        if not mask_path.exists():
            print(f"Skipping {fname}: no matching mask in {cancer_mask_dir}")
            continue

        pid = extract_patient_id(fname)
        print(f"Extracting radiomics for {fname} (patient={pid})...")

        if has_external_controls or not derive_parenchyma_controls:
            # Whole-pancreas or tumor ROI for cancer cases vs external healthy controls
            feats = extract_features_from_nifti_pair(
                img_path, mask_path, roi_label=None, prefer_pyradiomics=prefer_pyradiomics
            )
            if feats:
                rows.append({"filename": fname, "patient_id": pid, "roi_type": "whole_pancreas_pdac", "label": 1, **feats})
        else:
            # Extract paired tumor lesion (label=2 -> class 1) and non-tumorous parenchyma (label=1 -> class 0)
            tumor_feats = extract_features_from_nifti_pair(
                img_path, mask_path, roi_label=2, prefer_pyradiomics=prefer_pyradiomics
            )
            if tumor_feats:
                rows.append({"filename": fname, "patient_id": pid, "roi_type": "tumor_mass", "label": 1, **tumor_feats})

            parenchyma_feats = extract_features_from_nifti_pair(
                img_path, mask_path, roi_label=1, prefer_pyradiomics=prefer_pyradiomics
            )
            if parenchyma_feats:
                rows.append(
                    {
                        "filename": fname,
                        "patient_id": pid,
                        "roi_type": "normal_parenchyma",
                        "label": 0,
                        **parenchyma_feats,
                    }
                )

    for fname in healthy_files:
        img_path = healthy_img_dir / fname
        mask_path = healthy_mask_dir / fname
        if not mask_path.exists():
            continue
        pid = f"healthy_{extract_patient_id(fname)}"
        print(f"Extracting healthy control radiomics for {fname}...")
        feats = extract_features_from_nifti_pair(
            img_path, mask_path, roi_label=None, prefer_pyradiomics=prefer_pyradiomics
        )
        if feats:
            rows.append({"filename": fname, "patient_id": pid, "roi_type": "healthy_control", "label": 0, **feats})

    if not rows:
        raise RuntimeError("No valid radiomics features were extracted from the provided directories.")

    df = pd.DataFrame(rows)
    output_csv = Path(output_csv)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Saved radiomics CSV ({df.shape[0]} samples, {df.shape[1]} columns) to: {output_csv}")
    return df


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract 3D CT radiomics features into a labeled CSV.")
    parser.add_argument("--image-dir", type=Path, default=RAW_IMAGES_DIR)
    parser.add_argument("--mask-dir", type=Path, default=RAW_LABELS_DIR)
    parser.add_argument("--healthy-dir", type=Path, default=HEALTHY_CONTROLS_DIR)
    parser.add_argument("--output-csv", type=Path, default=RADIOMICS_CSV)
    parser.add_argument(
        "--no-parenchyma-controls",
        action="store_true",
        help="Disable deriving normal parenchyma (label=1) control rows when Healthy_Controls is absent.",
    )
    parser.add_argument("--numpy-only", action="store_true", help="Force pure-NumPy 3D radiomics extractor.")
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    run_cohort_extraction(
        cancer_image_dir=args.image_dir,
        cancer_mask_dir=args.mask_dir,
        healthy_dir=args.healthy_dir,
        output_csv=args.output_csv,
        derive_parenchyma_controls=not args.no_parenchyma_controls,
        prefer_pyradiomics=not args.numpy_only,
    )
