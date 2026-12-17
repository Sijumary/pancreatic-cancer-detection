"""Predict pancreatic cancer/lesion risk probability from radiomics features or a CT + mask NIfTI pair."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import XGBOOST_PIPELINE_PATH
from radiomics_pipeline.radiomics_feature_extraction import extract_features_from_nifti_pair


def normalize_model_artifact(raw_loaded: Any) -> Dict[str, Any]:
    """Normalize v2 dict artifacts, legacy `(model, columns)` tuples, and bare estimators."""
    if isinstance(raw_loaded, dict) and "pipeline" in raw_loaded:
        return raw_loaded
    if isinstance(raw_loaded, tuple) and len(raw_loaded) == 2:
        estimator, columns = raw_loaded
        return {"pipeline": estimator, "feature_names": list(columns), "feature_stats": {}}
    return {
        "pipeline": raw_loaded,
        "feature_names": list(getattr(raw_loaded, "feature_names_in_", [])),
        "feature_stats": {},
    }


def load_risk_artifact(model_path: Path = XGBOOST_PIPELINE_PATH) -> Dict[str, Any]:
    """Load and normalize serialized XGBoost risk pipeline artifact."""
    import joblib

    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Trained radiomics model not found at '{model_path}'. Train it with:\n"
            f"  python radiomics_pipeline/train_xgboost.py"
        )
    return normalize_model_artifact(joblib.load(model_path))


def predict_risk_from_features(features_row: Dict[str, Any], artifact: Dict[str, Any]) -> float:
    """Align a single patient's radiomics dictionary to training feature columns and return risk in [0, 1]."""
    pipeline = artifact["pipeline"]
    feature_names = artifact.get("feature_names") or []

    if feature_names:
        aligned = {col: pd.to_numeric(features_row.get(col, float("nan")), errors="coerce") for col in feature_names}
        df = pd.DataFrame([aligned], columns=feature_names)
    else:
        clean = {
            k: v
            for k, v in features_row.items()
            if k not in {"filename", "patient_id", "roi_type", "label", "split"}
        }
        df = pd.DataFrame([clean]).select_dtypes(include=["number"])

    # Note: v2 Pipeline starts with SimpleImputer(strategy="median"); for legacy bare models, fillna(0.0)
    if not hasattr(pipeline, "steps"):
        df = df.fillna(0.0)

    prob = float(pipeline.predict_proba(df)[0, 1])
    return round(prob, 4)


def predict_risk_from_nifti(
    image_path: Path,
    mask_path: Path,
    model_path: Path = XGBOOST_PIPELINE_PATH,
    roi_label: Optional[int] = None,
) -> Dict[str, Any]:
    """Extract 3D radiomics features from a CT + mask NIfTI pair and compute cancer risk probability."""
    artifact = load_risk_artifact(model_path)
    features = extract_features_from_nifti_pair(image_path=image_path, mask_path=mask_path, roi_label=roi_label)
    if not features:
        return {
            "cancer_risk_probability": 0.0,
            "features": {},
            "note": "Mask ROI contains fewer than 4 foreground voxels; risk defaulted to 0.0.",
        }

    prob = predict_risk_from_features(features, artifact)
    return {
        "cancer_risk_probability": prob,
        "features": features,
        "feature_stats": artifact.get("feature_stats", {}),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predict pancreatic cancer risk from CT + mask NIfTI files.")
    parser.add_argument("--ct", type=Path, required=True, help="Input CT scan (.nii.gz).")
    parser.add_argument("--mask", type=Path, required=True, help="Predicted or ground-truth mask (.nii.gz).")
    parser.add_argument("--model", type=Path, default=XGBOOST_PIPELINE_PATH, help="Path to trained XGBoost .pkl.")
    parser.add_argument("--roi-label", type=int, default=None, help="Optional specific integer label inside mask.")
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    out = predict_risk_from_nifti(args.ct, args.mask, model_path=args.model, roi_label=args.roi_label)
    print(f"Cancer risk probability: {out['cancer_risk_probability']:.4f}")
