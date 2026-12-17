"""Train the pancreatic tumor segmentation U-Net using the unified trainer."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from training.train_unet import build_arg_parser, train_segmentation_model


if __name__ == "__main__":
    args = build_arg_parser(default_task="tumor").parse_args()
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
