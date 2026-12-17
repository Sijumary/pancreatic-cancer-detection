"""Centralized configuration, CT Hounsfield Unit preprocessing, and patient-level split utilities."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Project Directory Layout (zero hardcoded user paths or fragile '../' paths)
# ---------------------------------------------------------------------------
PROJECT_ROOT: Path = Path(__file__).resolve().parent

DATA_ROOT: Path = Path(os.environ.get("PANCREAS_DATA_ROOT", PROJECT_ROOT / "data"))
RAW_TASK07_DIR: Path = DATA_ROOT / "Task07_Pancreas"
RAW_IMAGES_DIR: Path = RAW_TASK07_DIR / "imagesTr"
RAW_LABELS_DIR: Path = RAW_TASK07_DIR / "labelsTr"
HEALTHY_CONTROLS_DIR: Path = DATA_ROOT / "Healthy_Controls"

PROCESSED_DIR: Path = Path(
    os.environ.get("PANCREAS_PROCESSED_DIR", PROJECT_ROOT / "processed_dataset")
)
PANCREAS_IMAGES_DIR: Path = PROCESSED_DIR / "images"
PANCREAS_MASKS_DIR: Path = PROCESSED_DIR / "masks"
MULTICLASS_MASKS_DIR: Path = PROCESSED_DIR / "multiclass_masks"
MANIFEST_CSV: Path = PROCESSED_DIR / "manifest.csv"
SPLITS_JSON: Path = PROCESSED_DIR / "splits.json"
RADIOMICS_CSV: Path = PROCESSED_DIR / "radiomics_features.csv"

TUMOR_DATASET_DIR: Path = Path(
    os.environ.get("PANCREAS_TUMOR_DIR", PROJECT_ROOT / "tumor_dataset")
)
TUMOR_IMAGES_DIR: Path = TUMOR_DATASET_DIR / "images"
TUMOR_MASKS_DIR: Path = TUMOR_DATASET_DIR / "masks"
TUMOR_MANIFEST_CSV: Path = TUMOR_DATASET_DIR / "manifest.csv"

MODELS_DIR: Path = Path(os.environ.get("PANCREAS_MODELS_DIR", PROJECT_ROOT / "models"))
PANCREAS_MODEL_PATH: Path = MODELS_DIR / "pancreas_unet.pth"
LEGACY_PANCREAS_MODEL_PATH: Path = PROJECT_ROOT / "training" / "models" / "pancreas_unet_windows.pth"
TUMOR_MODEL_PATH: Path = MODELS_DIR / "tumor_unet.pth"
LEGACY_TUMOR_MODEL_PATH: Path = PROJECT_ROOT / "training" / "models" / "tumor_unet.pth"
MULTICLASS_MODEL_PATH: Path = MODELS_DIR / "multiclass_unet.pth"
XGBOOST_PIPELINE_PATH: Path = MODELS_DIR / "xgboost_cancer_pipeline.pkl"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
SCREENSHOTS_DIR: Path = PROJECT_ROOT / "screenshots"
RADIOMICS_PARAMS_YAML: Path = PROJECT_ROOT / "radiomics_pipeline" / "radiomics_params.yaml"

# ---------------------------------------------------------------------------
# Medical Imaging Constants (Abdominal Soft-Tissue CT Window)
# ---------------------------------------------------------------------------
# Standard abdominal/pancreatic portal-venous CT soft-tissue window:
# Window Level ~ 70 HU, Window Width ~ 340 HU -> [-100, +240] HU.
DEFAULT_HU_MIN: float = -100.0
DEFAULT_HU_MAX: float = 240.0
DEFAULT_SEED: int = 42


def seed_everything(seed: int = DEFAULT_SEED) -> None:
    """Seed Python, NumPy, and PyTorch (if installed) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def extract_patient_id(filename: str) -> str:
    """Extract clean patient/volume identifier from a NIfTI or slice filename.

    Examples:
        'pancreas_001.nii.gz' -> 'pancreas_001'
        'pancreas_001_z042.png' -> 'pancreas_001'
    """
    name = Path(filename).name
    for suffix in (".nii.gz", ".nii", ".png", ".jpg"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    if "_z" in name:
        base, maybe_slice = name.rsplit("_z", 1)
        if maybe_slice.isdigit():
            return base
    return name


def list_valid_nifti_files(directory: Path) -> List[str]:
    """Return sorted NIfTI filenames while filtering hidden/macOS resource-fork files."""
    if not directory.exists():
        return []
    return sorted(
        f.name
        for f in directory.iterdir()
        if f.is_file()
        and not f.name.startswith(".")
        and not f.name.startswith("._")
        and (f.name.endswith(".nii.gz") or f.name.endswith(".nii"))
    )


def window_and_normalize_hu(
    ct_array: np.ndarray,
    hu_min: float = DEFAULT_HU_MIN,
    hu_max: float = DEFAULT_HU_MAX,
) -> np.ndarray:
    """Clip CT intensities to an abdominal HU window and scale to [0.0, 1.0] float32.

    Unlike per-slice min-max scaling, fixed HU windowing preserves physical tissue
    attenuation across slices regardless of dense bone, metal stents, or air pockets.
    """
    if hu_max <= hu_min:
        raise ValueError(f"hu_max ({hu_max}) must be strictly greater than hu_min ({hu_min}).")
    clipped = np.clip(np.asarray(ct_array, dtype=np.float32), hu_min, hu_max)
    return ((clipped - hu_min) / (hu_max - hu_min)).astype(np.float32)


def extract_2_5d_slab(
    volume: np.ndarray,
    z_idx: int,
    context_slices: int = 1,
) -> np.ndarray:
    """Extract a 2.5D slab around `z_idx` with boundary clamping.

    With `context_slices=1`, returns shape `(H, W, 3)` corresponding to `[z-1, z, z+1]`.
    With `context_slices=0`, returns shape `(H, W)` for standard 2D mode.
    """
    if volume.ndim != 3:
        raise ValueError(f"Expected 3D CT volume (H, W, D), got shape {volume.shape}.")
    depth = volume.shape[2]
    if not (0 <= z_idx < depth):
        raise IndexError(f"Slice index {z_idx} out of range for depth {depth}.")

    if context_slices == 0:
        return volume[:, :, z_idx]

    indices = [min(max(z_idx + offset, 0), depth - 1) for offset in range(-context_slices, context_slices + 1)]
    return np.stack([volume[:, :, idx] for idx in indices], axis=-1)


def create_patient_splits(
    patient_ids: Iterable[str],
    train_ratio: float = 0.75,
    val_ratio: float = 0.15,
    seed: int = DEFAULT_SEED,
) -> Dict[str, List[str]]:
    """Partition unique patient IDs into leakage-free train, val, and test splits."""
    unique_ids = sorted(set(patient_ids))
    if not unique_ids:
        return {"train": [], "val": [], "test": []}

    rng = random.Random(seed)
    shuffled = list(unique_ids)
    rng.shuffle(shuffled)

    n = len(shuffled)
    if n == 1:
        return {"train": shuffled, "val": [], "test": []}
    if n == 2:
        return {"train": [shuffled[0]], "val": [shuffled[1]], "test": []}

    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1

    train_ids = sorted(shuffled[:n_train])
    val_ids = sorted(shuffled[n_train : n_train + n_val])
    test_ids = sorted(shuffled[n_train + n_val :])
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def save_patient_splits(splits: Dict[str, Sequence[str]], path: Path = SPLITS_JSON) -> Path:
    """Save patient-level train/val/test split dictionary as JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {k: list(v) for k, v in splits.items()}
    path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    return path


def load_patient_splits(path: Path = SPLITS_JSON) -> Dict[str, List[str]]:
    """Load patient-level train/val/test split dictionary from JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_model_path(preferred: Path, legacy: Path | None = None) -> Path:
    """Return `preferred` model checkpoint path, falling back to `legacy` if only it exists."""
    if preferred.exists():
        return preferred
    if legacy is not None and legacy.exists():
        return legacy
    return preferred
