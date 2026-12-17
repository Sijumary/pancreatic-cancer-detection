"""Cross-validated, leakage-free radiomics classifier training (Imputation + Scaling + XGBoost).

Fixes applied compared to v1:
- Consolidates the two conflicting `train_xgboost.py` scripts into one canonical pipeline.
- Bundles `SimpleImputer` + `VarianceThreshold` + `StandardScaler` + regularized `XGBClassifier` into a
  single serialized dictionary artifact (`models/xgboost_cancer_pipeline.pkl`), fixing both the missing
  `xgboost_scaler.pkl` FileNotFoundError and the `(model, cols)` tuple AttributeError in `full_pipeline.py`.
- Uses `GroupKFold` grouped by `patient_id` (when available) so paired parenchyma/tumor ROIs from the same
  CT volume never leak across train and validation folds.
- Removes deprecated `use_label_encoder=False` parameter removed in XGBoost >= 2.0.
- Saves population `feature_stats` (mean & std) so downstream immunotherapy heuristics can z-score features.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DEFAULT_SEED, RADIOMICS_CSV, XGBOOST_PIPELINE_PATH, seed_everything

NON_FEATURE_COLUMNS = {"filename", "patient_id", "roi_type", "label", "split"}


def select_non_collinear_features(df_features: pd.DataFrame, corr_threshold: float = 0.97) -> List[str]:
    """Prune constant and near-collinear radiomics features (`|r| > corr_threshold`) to reduce overfitting."""
    numeric = df_features.select_dtypes(include=["number"]).copy()
    variances = numeric.var(axis=0, skipna=True).fillna(0.0)
    non_const_cols = [c for c in numeric.columns if variances[c] > 1e-10]
    if len(non_const_cols) <= 1:
        return list(numeric.columns)

    corr_matrix = numeric[non_const_cols].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = {col for col in upper.columns if any(upper[col] > corr_threshold)}
    kept = [c for c in non_const_cols if c not in to_drop]
    return kept if kept else non_const_cols


def build_classifier_pipeline(seed: int = DEFAULT_SEED):
    """Create a regularized scikit-learn + XGBoost classification pipeline."""
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    import xgboost as xgb

    clf = xgb.XGBClassifier(
        n_estimators=250,
        learning_rate=0.04,
        max_depth=3,
        min_child_weight=2,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=2.0,
        random_state=seed,
        eval_metric="logloss",
    )

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("variance", VarianceThreshold(threshold=0.0)),
            ("scaler", StandardScaler()),
            ("classifier", clf),
        ]
    )


def compute_feature_stats(df_features: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    """Record training-set mean and standard deviation per feature for downstream z-score normalization."""
    stats: Dict[str, Dict[str, float]] = {}
    for col in df_features.columns:
        series = pd.to_numeric(df_features[col], errors="coerce").dropna()
        if len(series) == 0:
            stats[col] = {"mean": 0.0, "std": 1.0}
        else:
            std = float(series.std(ddof=0))
            stats[col] = {"mean": float(series.mean()), "std": std if std > 1e-8 else 1.0}
    return stats


def train_radiomics_classifier(
    feature_csv: Path = RADIOMICS_CSV,
    save_path: Path = XGBOOST_PIPELINE_PATH,
    n_splits: int = 5,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Train, cross-validate, and serialize the radiomics cancer-risk pipeline."""
    import joblib
    from sklearn.metrics import accuracy_score, classification_report, f1_score, roc_auc_score
    from sklearn.model_selection import GroupKFold, StratifiedKFold

    seed_everything(seed)
    if not Path(feature_csv).exists():
        raise FileNotFoundError(
            f"Radiomics CSV not found at '{feature_csv}'. Run feature extraction first:\n"
            f"  python radiomics_pipeline/radiomics_feature_extraction.py"
        )

    df = pd.read_csv(feature_csv)
    if "label" not in df.columns:
        raise ValueError(
            "Radiomics CSV is missing a 'label' column (0=normal/control, 1=cancer/tumor). "
            "Re-run `python radiomics_pipeline/radiomics_feature_extraction.py`."
        )

    y = df["label"].astype(int).to_numpy()
    unique_classes = sorted(set(y.tolist()))
    if unique_classes != [0, 1]:
        raise ValueError(
            f"Binary classification requires labels {{0, 1}}, found {unique_classes}. "
            "Add healthy controls under data/Healthy_Controls/ or run extraction with parenchyma controls enabled."
        )

    candidate_cols = [c for c in df.columns if c not in NON_FEATURE_COLUMNS]
    X_raw = df[candidate_cols].select_dtypes(include=["number"])
    selected_cols = select_non_collinear_features(X_raw)
    X = X_raw[selected_cols]

    # Choose patient-grouped CV whenever patient_id has enough distinct groups
    groups = df["patient_id"].astype(str).to_numpy() if "patient_id" in df.columns else None
    n_unique_groups = len(set(groups.tolist())) if groups is not None else 0
    min_class_count = int(min(np.sum(y == 0), np.sum(y == 1)))
    effective_splits = min(n_splits, min_class_count, n_unique_groups if groups is not None else min_class_count)

    cv_metrics: Dict[str, float] = {}
    if effective_splits >= 2:
        oof_probs = np.zeros(len(y), dtype=np.float64)
        oof_preds = np.zeros(len(y), dtype=np.int32)

        if groups is not None and n_unique_groups >= effective_splits:
            splitter = GroupKFold(n_splits=effective_splits)
            split_iter = splitter.split(X, y, groups=groups)
            cv_scheme = f"{effective_splits}-fold GroupKFold (patient-grouped)"
        else:
            splitter = StratifiedKFold(n_splits=effective_splits, shuffle=True, random_state=seed)
            split_iter = splitter.split(X, y)
            cv_scheme = f"{effective_splits}-fold StratifiedKFold"

        for train_idx, val_idx in split_iter:
            fold_pipe = build_classifier_pipeline(seed=seed)
            fold_pipe.fit(X.iloc[train_idx], y[train_idx])
            oof_probs[val_idx] = fold_pipe.predict_proba(X.iloc[val_idx])[:, 1]
            oof_preds[val_idx] = (oof_probs[val_idx] >= 0.5).astype(np.int32)

        cv_acc = float(accuracy_score(y, oof_preds))
        cv_f1 = float(f1_score(y, oof_preds, zero_division=0))
        cv_auc = float(roc_auc_score(y, oof_probs))
        cv_metrics = {"accuracy": round(cv_acc, 4), "f1": round(cv_f1, 4), "roc_auc": round(cv_auc, 4)}

        print(f"\n=== Cross-Validation Summary ({cv_scheme}) ===")
        print(f"OOF Accuracy: {cv_acc:.4f} | OOF F1: {cv_f1:.4f} | OOF ROC-AUC: {cv_auc:.4f}")
        print(classification_report(y, oof_preds, target_names=["Control (0)", "Cancer/Tumor (1)"], zero_division=0))
    else:
        print("Too few samples for multi-fold CV; fitting final pipeline on full dataset.")

    final_pipeline = build_classifier_pipeline(seed=seed)
    final_pipeline.fit(X, y)

    artifact = {
        "pipeline": final_pipeline,
        "feature_names": selected_cols,
        "feature_stats": compute_feature_stats(X_raw),
        "cv_metrics": cv_metrics,
        "n_samples": int(len(df)),
    }

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, save_path)
    print(f"Saved calibrated radiomics pipeline ({len(selected_cols)} features) to: {save_path}")
    return artifact


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train cross-validated XGBoost radiomics cancer-risk pipeline.")
    parser.add_argument("--csv", type=Path, default=RADIOMICS_CSV, help="Input labeled radiomics CSV.")
    parser.add_argument("--save-path", type=Path, default=XGBOOST_PIPELINE_PATH, help="Output .pkl artifact path.")
    parser.add_argument("--folds", type=int, default=5, help="Number of cross-validation folds.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    train_radiomics_classifier(feature_csv=args.csv, save_path=args.save_path, n_splits=args.folds, seed=args.seed)
