"""Exploratory CAR-T target hypothesis ranking from standardized CT radiomics phenotypes.

Note: CT imaging cannot directly measure cell-surface antigen expression (which requires IHC / RNA-seq
biopsy confirmation). These scores represent literature-motivated radiogenomic research priors intended
to be replaced by a supervised multi-modal model trained on paired TCIA/CPTAC-PDA imaging + transcriptomics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

ANTIGEN_PROFILES = {
    "Claudin 18.2 (CLDN18.2)": {
        "description": "Tight-junction protein enriched in pancreatic ductal neoplasia; requires IHC confirmation.",
        "car_generation": "2nd / 3rd gen",
        "toxicity_profile": "Low-Moderate — gastric mucosal on-target/off-tumor signal monitored in trials",
        "attenuation_weight": 0.40,
        "heterogeneity_weight": 0.35,
        "irregularity_weight": 0.25,
    },
    "Mesothelin (MSLN)": {
        "description": "Expressed across a high proportion of PDACs; widely studied solid-tumor CAR-T antigen.",
        "car_generation": "4th gen (armored / TRUCK)",
        "toxicity_profile": "Moderate — serosal/pleural on-target expression studied in preclinical safety models",
        "attenuation_weight": 0.50,
        "heterogeneity_weight": 0.25,
        "irregularity_weight": 0.25,
    },
    "MUC1 (Tn-MUC1)": {
        "description": "Aberrantly glycosylated mucin associated with disorganized, high-entropy ductal lesions.",
        "car_generation": "3rd gen",
        "toxicity_profile": "Low-Moderate — glycoform-selective binders reduce normal epithelial binding",
        "attenuation_weight": 0.20,
        "heterogeneity_weight": 0.55,
        "irregularity_weight": 0.25,
    },
    "CEA (CEACAM5)": {
        "description": "Classic adenocarcinoma surface marker explored in locoregional & systemic PDAC studies.",
        "car_generation": "2nd gen",
        "toxicity_profile": "Moderate — gastrointestinal epithelial expression tracked in dose-escalation studies",
        "attenuation_weight": 0.30,
        "heterogeneity_weight": 0.30,
        "irregularity_weight": 0.40,
    },
}


def predict_best_antigen(
    radiomics_features: Dict[str, Any],
    feature_stats: Optional[Dict[str, Dict[str, float]]] = None,
) -> List[Dict[str, Any]]:
    """Rank candidate PDAC CAR-T research targets using standardized radiomics phenotype signals."""
    mean_hu = float(radiomics_features.get("original_firstorder_Mean", 55.0))
    entropy = float(radiomics_features.get("original_firstorder_Entropy", 2.5))
    sphericity = float(radiomics_features.get("original_shape_Sphericity", 0.65))

    # Proper soft-tissue HU scaling [-50, +180] HU -> [0, 1] (fixing v1 `intensity / 500` truncation of negative HU)
    if feature_stats and "original_firstorder_Mean" in feature_stats:
        mu = feature_stats["original_firstorder_Mean"]["mean"]
        sd = max(feature_stats["original_firstorder_Mean"]["std"], 1e-8)
        norm_attenuation = float(1.0 / (1.0 + np.exp(-np.clip((mean_hu - mu) / sd, -4.0, 4.0))))
    else:
        norm_attenuation = float(np.clip((mean_hu - (-50.0)) / 230.0, 0.0, 1.0))

    norm_heterogeneity = float(np.clip((entropy - 0.8) / (4.5 - 0.8), 0.0, 1.0))
    norm_irregularity = float(np.clip(1.0 - np.clip(sphericity, 0.0, 1.0), 0.0, 1.0))

    scored: List[Dict[str, Any]] = []
    for antigen, profile in ANTIGEN_PROFILES.items():
        score = (
            profile["attenuation_weight"] * norm_attenuation
            + profile["heterogeneity_weight"] * norm_heterogeneity
            + profile["irregularity_weight"] * norm_irregularity
        )
        scored.append(
            {
                "antigen": antigen,
                "match_score": round(float(np.clip(score, 0.0, 1.0)), 3),
                "car_generation": profile["car_generation"],
                "description": profile["description"],
                "side_effect_risk": profile["toxicity_profile"],
            }
        )

    return sorted(scored, key=lambda x: (-x["match_score"], x["antigen"]))
