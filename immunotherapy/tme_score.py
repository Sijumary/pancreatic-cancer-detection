"""Tumor Microenvironment (TME) stromal hostility proxy score from standardized CT radiomics.

Fixes applied compared to v1:
- Removed circular self-import (`from immunotherapy.tme_score import compute_tme_hostility_score`)
  that caused an immediate `ImportError` on module import.
- Fixed sigmoid saturation bug: previously raw unscaled `original_glcm_Contrast` (20-500+) was averaged
  with `Sphericity` (0-1), saturating `1 / (1 + exp(-raw))` to ~1.000 for all scans.
- Properly inverts `original_shape_Sphericity` (`1 - sphericity` = morphological irregularity).
- Always returns a complete schema (no missing `'tme_hostility_score'` KeyError when features are partial).
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np

# Reference abdominal CT radiomics ranges (min, max, invert_direction, weight)
# Used when cohort-level `feature_stats` (mean/std) are not provided.
STROMA_FEATURE_SPECS = {
    "original_glcm_Contrast": {"min": 0.0, "max": 25.0, "invert": False, "weight": 0.30},
    "original_glcm_Correlation": {"min": -0.1, "max": 0.9, "invert": False, "weight": 0.20},
    "original_shape_Sphericity": {"min": 0.25, "max": 0.95, "invert": True, "weight": 0.25},
    "original_firstorder_Entropy": {"min": 0.8, "max": 4.5, "invert": False, "weight": 0.25},
}


def _scale_feature_to_unit_interval(
    feat_name: str,
    raw_value: float,
    spec: Dict[str, Any],
    feature_stats: Optional[Dict[str, Dict[str, float]]] = None,
) -> float:
    """Normalize a radiomics feature to [0.0, 1.0] via cohort z-score sigmoid or calibrated range."""
    val = float(raw_value)
    if feature_stats and feat_name in feature_stats:
        mu = float(feature_stats[feat_name].get("mean", 0.0))
        sd = max(float(feature_stats[feat_name].get("std", 1.0)), 1e-8)
        z = np.clip((val - mu) / sd, -4.0, 4.0)
        if spec["invert"]:
            z = -z
        return float(1.0 / (1.0 + np.exp(-z)))

    lo, hi = float(spec["min"]), float(spec["max"])
    unit = float(np.clip((val - lo) / max(hi - lo, 1e-8), 0.0, 1.0))
    return (1.0 - unit) if spec["invert"] else unit


def compute_tme_hostility_score(
    radiomics_features: Dict[str, Any],
    feature_stats: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Compute a normalized [0, 1] stromal hostility research proxy score from CT radiomics."""
    weighted_sum = 0.0
    total_weight = 0.0
    used_features: Dict[str, float] = {}

    for feat_name, spec in STROMA_FEATURE_SPECS.items():
        if feat_name in radiomics_features and radiomics_features[feat_name] is not None:
            try:
                raw_val = float(radiomics_features[feat_name])
            except (TypeError, ValueError):
                continue
            if np.isnan(raw_val):
                continue

            norm_val = _scale_feature_to_unit_interval(feat_name, raw_val, spec, feature_stats)
            w = float(spec["weight"])
            weighted_sum += w * norm_val
            total_weight += w
            used_features[feat_name] = round(norm_val, 3)

    if total_weight == 0.0:
        # Safe neutral fallback instead of returning an incomplete dict that triggers KeyError downstream
        return {
            "tme_hostility_score": 0.5,
            "t_cell_infiltration_probability": 0.5,
            "normalized_components": {},
            "interpretation": "Insufficient radiomics texture/shape features available; defaulted to neutral (0.50).",
            "research_hypothesis": "Extract full 3D GLCM + shape radiomics to evaluate stromal barrier proxies.",
        }

    score = float(np.clip(weighted_sum / total_weight, 0.0, 1.0))
    infiltration_prob = round(1.0 - score, 3)

    if score >= 0.67:
        interpretation = "High desmoplastic/stromal heterogeneity proxy — potential physical barrier to T-cell entry."
        hypothesis = (
            "Research literature explores stroma-modulating co-therapies (e.g., FAP-targeted or ECM-remodeling "
            "strategies) in high-stroma PDAC phenotypes."
        )
    elif score >= 0.38:
        interpretation = "Moderate stromal barrier proxy — intermediate textural heterogeneity and mass irregularity."
        hypothesis = "Candidate phenotype for studying armored/4th-gen CAR-T or checkpoint-combination models."
    else:
        interpretation = "Lower stromal hostility proxy — relatively homogeneous, well-circumscribed ROI."
        hypothesis = "Comparatively favorable imaging proxy for immune effector infiltration studies."

    return {
        "tme_hostility_score": round(score, 3),
        "t_cell_infiltration_probability": infiltration_prob,
        "normalized_components": used_features,
        "interpretation": interpretation,
        "research_hypothesis": hypothesis,
    }
