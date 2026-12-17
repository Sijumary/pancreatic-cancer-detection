"""Exploratory Cytokine Release Syndrome (CRS) research risk index for preclinical modeling.

Fixes applied compared to v1:
- Validates probability inputs onto [0, 1] and incorporates physical 3D lesion volume (`VoxelVolume`)
  when present as an anatomical tumor-burden factor.
- Replaces prescriptive clinical medication/dosing instructions with non-prescriptive translational
  research stratification notes suitable for an educational/research repository.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np


def estimate_crs_risk(
    cancer_risk_probability: float,
    tme_score: float,
    selected_antigen: str,
    lesion_volume_mm3: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute a bounded [0, 1] heuristic CRS research risk index."""
    prob = float(np.clip(cancer_risk_probability, 0.0, 1.0))
    stroma = float(np.clip(tme_score, 0.0, 1.0))

    antigen_crs_priors = {
        "Mesothelin (MSLN)": 0.65,
        "Claudin 18.2 (CLDN18.2)": 0.35,
        "MUC1 (Tn-MUC1)": 0.40,
        "MUC1": 0.40,
        "CEA (CEACAM5)": 0.35,
        "CEA (Carcinoembryonic Antigen)": 0.35,
    }
    antigen_prior = antigen_crs_priors.get(selected_antigen, 0.45)
    infiltration_ease = 1.0 - stroma

    # Optional lesion volume factor (saturating around 30 mL = 30,000 mm³)
    if lesion_volume_mm3 is not None and lesion_volume_mm3 > 0:
        volume_burden = float(np.clip(lesion_volume_mm3 / 30000.0, 0.0, 1.0))
        burden_signal = 0.65 * prob + 0.35 * volume_burden
    else:
        burden_signal = prob

    crs_score = float(np.clip(0.50 * burden_signal + 0.30 * infiltration_ease + 0.20 * antigen_prior, 0.0, 1.0))

    if crs_score >= 0.65:
        grade = "ELEVATED_RESEARCH_SIGNAL"
        research_note = (
            "High simulated effector-activation index (elevated tumor-burden signal paired with lower stromal "
            "barrier proxy). Literature associates high antigen burden + rapid T-cell expansion with elevated "
            "IL-6/IFN-gamma dynamics in solid-tumor CAR-T models."
        )
    elif crs_score >= 0.35:
        grade = "MODERATE_RESEARCH_SIGNAL"
        research_note = (
            "Intermediate simulated cytokine-activation index; balanced tumor-burden proxy and stromal resistance."
        )
    else:
        grade = "LOW_RESEARCH_SIGNAL"
        research_note = (
            "Lower simulated acute systemic cytokine index (low tumor-risk signal or high desmoplastic barrier proxy)."
        )

    return {
        "crs_risk_score": round(crs_score, 3),
        "crs_grade": grade,
        "research_note": research_note,
    }
