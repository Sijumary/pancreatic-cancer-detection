# Salivary Biomarker Research Database

Phase 1 of the salivary biomarker extension to the pancreatic cancer CT/radiomics research repository.

## Scope

This module curates literature-derived candidate proteins and their evidence metadata.
It does not diagnose pancreatic cancer and does not establish clinical validity.

## Initial candidate panel

- KRT14 — UniProt P02533
- LPO — UniProt P22079
- KRT16 — current human UniProt P08779; the 2020 paper's text reports P08730.
  This discrepancy is deliberately preserved for review before assay procurement.
- KRT17 — UniProt Q04695
- PPIB — UniProt P23284

## Run

From the repository root:

```bash
python -m salivary_biomarkers.validate_database
pytest -q tests/test_biomarker_database.py
```

## Primary literature

Deutsch O, et al. (2020). Possible proteomic biomarkers for the detection of
pancreatic cancer in oral fluids. Scientific Reports 10, 21995.
DOI: https://doi.org/10.1038/s41598-020-78922-x

The study included 15 pancreatic cancer patients and 16 healthy controls;
individual label-free quantitative mass spectrometry used 10 cases and
10 controls. Findings are exploratory and require independent validation.

## Important next review tasks

1. Confirm protein accession/identity against the paper's supplementary data.
2. Check each target's assay availability and whether the assay detects the intended
   isoform or protein form in saliva.
3. Add independent publications and clinically relevant disease controls.
4. Do not select ELISA kits until target identity, matrix compatibility, and
   analytical performance documentation have been reviewed.
