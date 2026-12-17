"""Orchestrate exploratory TME, antigen-ranking, and CRS research heuristics from CT radiomics."""

from __future__ import annotations

from typing import Any, Dict, Optional

from immunotherapy.antigen_predictor import predict_best_antigen
from immunotherapy.crs_risk import estimate_crs_risk
from immunotherapy.tme_score import compute_tme_hostility_score


def run_immune_optimization(
    radiomics_features: Dict[str, Any],
    cancer_risk_probability: float,
    feature_stats: Optional[Dict[str, Dict[str, float]]] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Generate an exploratory radiogenomic & immunotherapy research summary (non-clinical)."""
    tme = compute_tme_hostility_score(radiomics_features, feature_stats=feature_stats)
    antigens = predict_best_antigen(radiomics_features, feature_stats=feature_stats)
    top_antigen = antigens[0]

    lesion_vol = radiomics_features.get("original_shape_VoxelVolume")
    vol_float = float(lesion_vol) if isinstance(lesion_vol, (int, float)) else None

    crs = estimate_crs_risk(
        cancer_risk_probability=cancer_risk_probability,
        tme_score=tme["tme_hostility_score"],
        selected_antigen=top_antigen["antigen"],
        lesion_volume_mm3=vol_float,
    )

    if verbose:
        print("\n=== EXPLORATORY IMMUNOTHERAPY RESEARCH MODULE (NON-CLINICAL) ===")
        print(f"  [1] TME Stromal Hostility Proxy: {tme['tme_hostility_score']:.3f} -> {tme['interpretation']}")
        print(
            f"  [2] Top Research Antigen Hypothesis: {top_antigen['antigen']} "
            f"(score={top_antigen['match_score']:.3f}, {top_antigen['car_generation']})"
        )
        print(f"  [3] Simulated CRS Signal: {crs['crs_grade']} (score={crs['crs_risk_score']:.3f})")

    return {
        "cancer_risk_probability": round(float(cancer_risk_probability), 4),
        "tme_analysis": tme,
        "antigen_targets": antigens,
        "top_antigen": top_antigen,
        "crs_risk": crs,
        "disclaimer": (
            "Educational and computational research simulation only. Imaging heuristics cannot substitute "
            "for histopathology, IHC/RNA-seq antigen profiling, or clinical oncology evaluation."
        ),
    }
