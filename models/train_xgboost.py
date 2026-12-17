"""Backwards-compatible entrypoint delegating to the unified radiomics XGBoost trainer."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from radiomics_pipeline.train_xgboost import build_arg_parser, train_radiomics_classifier


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    train_radiomics_classifier(feature_csv=args.csv, save_path=args.save_path, n_splits=args.folds, seed=args.seed)
