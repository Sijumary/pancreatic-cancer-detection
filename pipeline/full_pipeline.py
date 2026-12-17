"""Unified end-to-end pipeline connecting 3D CT segmentation, radiomics, XGBoost risk, and research report.

Supports two execution modes:
1. Single 3D CT NIfTI volume (`--ct scan.nii.gz`):
     CT (.nii.gz) -> 3D Pancreas & Tumor U-Net Segmentation -> Aligned NIfTI Masks & Physical Volumetry
     -> 3D Radiomics Extraction (on predicted mask) -> Calibrated XGBoost Cancer Risk -> Research Report JSON
2. Batch Radiomics CSV (`--csv processed_dataset/radiomics_features.csv`):
     Evaluates all rows in a radiomics feature table and exports structured JSON predictions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import OUTPUTS_DIR, RADIOMICS_CSV, XGBOOST_PIPELINE_PATH
from immunotherapy.immune_pipeline import run_immune_optimization
from radiomics_pipeline.predict_cancer_risk import load_risk_artifact, predict_risk_from_features
from radiomics_pipeline.radiomics_feature_extraction import extract_features_from_nifti_pair


def run_single_ct_pipeline(
    ct_path: Path,
    xgb_model_path: Path = XGBOOST_PIPELINE_PATH,
    pancreas_model_path: Optional[Path] = None,
    tumor_model_path: Optional[Path] = None,
    multiclass_model_path: Optional[Path] = None,
    output_dir: Path = OUTPUTS_DIR,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run full 3D segmentation -> radiomics -> XGBoost -> research analysis on one CT volume."""
    from inference.analyze_ct_volume import analyze_ct_volume

    seg_summary = analyze_ct_volume(
        ct_path=ct_path,
        pancreas_model_path=pancreas_model_path,
        tumor_model_path=tumor_model_path,
        multiclass_model_path=multiclass_model_path,
        output_dir=output_dir,
        save_plot=True,
        show_plot=False,
    )

    # Prefer predicted tumor mask if non-empty (>= 4 voxels), otherwise evaluate whole predicted pancreas ROI
    if seg_summary["tumor_stats"]["voxel_count"] >= 4:
        roi_mask_path = Path(seg_summary["tumor_mask_path"])
        analyzed_roi = "predicted_tumor_mask"
    else:
        roi_mask_path = Path(seg_summary["pancreas_mask_path"])
        analyzed_roi = "predicted_pancreas_mask"

    radiomics_features = extract_features_from_nifti_pair(ct_path, roi_mask_path, roi_label=None)

    artifact = load_risk_artifact(xgb_model_path)
    cancer_risk = (
        predict_risk_from_features(radiomics_features, artifact)
        if radiomics_features
        else 0.0
    )

    immune_report = run_immune_optimization(
        radiomics_features=radiomics_features,
        cancer_risk_probability=cancer_risk,
        feature_stats=artifact.get("feature_stats"),
        verbose=verbose,
    )

    report = {
        "mode": "single_ct_end_to_end",
        "segmentation": seg_summary,
        "radiomics_roi_source": analyzed_roi,
        "radiomics_feature_count": len(radiomics_features),
        "analysis": immune_report,
    }

    report_path = Path(output_dir) / "full_pipeline_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if verbose:
        print(f"\nSaved end-to-end pipeline report to: {report_path}")
    return report


def run_batch_csv_pipeline(
    features_csv: Path = RADIOMICS_CSV,
    xgb_model_path: Path = XGBOOST_PIPELINE_PATH,
    output_json: Path = OUTPUTS_DIR / "batch_pipeline_report.json",
    verbose: bool = True,
) -> List[Dict[str, Any]]:
    """Run calibrated risk scoring + research report generation across a radiomics CSV."""
    if not Path(features_csv).exists():
        raise FileNotFoundError(
            f"Radiomics CSV not found at '{features_csv}'. Run feature extraction first:\n"
            f"  python radiomics_pipeline/radiomics_feature_extraction.py"
        )

    artifact = load_risk_artifact(xgb_model_path)
    df = pd.read_csv(features_csv)
    results: List[Dict[str, Any]] = []

    if verbose:
        print(f"\n=== BATCH PIPELINE START ({len(df)} records) ===")

    for idx, row in df.iterrows():
        row_dict = row.to_dict()
        sample_id = str(row_dict.get("patient_id") or row_dict.get("filename") or f"sample_{idx + 1}")
        if verbose:
            print(f"\n--- Record {idx + 1}: {sample_id} ---")

        cancer_risk = predict_risk_from_features(row_dict, artifact)
        immune_report = run_immune_optimization(
            radiomics_features=row_dict,
            cancer_risk_probability=cancer_risk,
            feature_stats=artifact.get("feature_stats"),
            verbose=verbose,
        )
        results.append({"sample_id": sample_id, "roi_type": row_dict.get("roi_type", "unknown"), **immune_report})

    output_json = Path(output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if verbose:
        print(f"\nSaved batch pipeline report ({len(results)} records) to: {output_json}")
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run end-to-end pancreatic CT AI pipeline.")
    parser.add_argument("--ct", type=Path, default=None, help="Optional raw 3D CT .nii.gz for full end-to-end run.")
    parser.add_argument("--csv", type=Path, default=RADIOMICS_CSV, help="Radiomics CSV for batch mode when --ct omitted.")
    parser.add_argument("--xgb-model", type=Path, default=XGBOOST_PIPELINE_PATH, help="Trained XGBoost pipeline .pkl.")
    parser.add_argument("--pancreas-model", type=Path, default=None)
    parser.add_argument("--tumor-model", type=Path, default=None)
    parser.add_argument("--multiclass-model", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=OUTPUTS_DIR)
    parser.add_argument("--quiet", action="store_true")
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    if args.ct is not None:
        run_single_ct_pipeline(
            ct_path=args.ct,
            xgb_model_path=args.xgb_model,
            pancreas_model_path=args.pancreas_model,
            tumor_model_path=args.tumor_model,
            multiclass_model_path=args.multiclass_model,
            output_dir=args.output_dir,
            verbose=not args.quiet,
        )
    else:
        run_batch_csv_pipeline(
            features_csv=args.csv,
            xgb_model_path=args.xgb_model,
            output_json=args.output_dir / "batch_pipeline_report.json",
            verbose=not args.quiet,
        )
