"""Create tumor segmentation slice dataset (`label == 2`) using shared HU-windowed preprocessing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    DEFAULT_HU_MAX,
    DEFAULT_HU_MIN,
    DEFAULT_SEED,
    RAW_IMAGES_DIR,
    RAW_LABELS_DIR,
    SPLITS_JSON,
    TUMOR_IMAGES_DIR,
    TUMOR_MANIFEST_CSV,
    TUMOR_MASKS_DIR,
)
from data_processing.preprocess_dataset import run_preprocessing


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract HU-windowed 2.5D/2D tumor segmentation dataset with patient-level splits."
    )
    parser.add_argument("--image-dir", type=Path, default=RAW_IMAGES_DIR, help="Input NIfTI imagesTr path.")
    parser.add_argument("--label-dir", type=Path, default=RAW_LABELS_DIR, help="Input NIfTI labelsTr path.")
    parser.add_argument("--out-images", type=Path, default=TUMOR_IMAGES_DIR, help="Output tumor slice PNG folder.")
    parser.add_argument("--out-masks", type=Path, default=TUMOR_MASKS_DIR, help="Output binary tumor mask folder.")
    parser.add_argument("--manifest", type=Path, default=TUMOR_MANIFEST_CSV, help="Output tumor CSV manifest.")
    parser.add_argument("--splits", type=Path, default=SPLITS_JSON, help="Shared patient splits JSON.")
    parser.add_argument("--hu-min", type=float, default=DEFAULT_HU_MIN)
    parser.add_argument("--hu-max", type=float, default=DEFAULT_HU_MAX)
    parser.add_argument("--context-slices", type=int, choices=[0, 1], default=1)
    parser.add_argument(
        "--neg-ratio",
        type=float,
        default=0.30,
        help="Negative-to-positive slice ratio so tumor detector sees non-tumor slices.",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    run_preprocessing(
        image_dir=args.image_dir,
        label_dir=args.label_dir,
        out_image_dir=args.out_images,
        out_mask_dir=args.out_masks,
        out_multiclass_dir=None,
        manifest_path=args.manifest,
        splits_path=args.splits,
        target_mode="tumor",
        hu_min=args.hu_min,
        hu_max=args.hu_max,
        context_slices=args.context_slices,
        neg_ratio=args.neg_ratio,
        seed=args.seed,
    )
