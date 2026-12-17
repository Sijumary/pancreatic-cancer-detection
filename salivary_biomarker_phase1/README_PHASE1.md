# Phase 1: Salivary biomarker database

Copy the `salivary_biomarkers/`, `data/saliva/`, and `tests/test_biomarker_database.py`
paths into the root of your existing repository. Do not overwrite existing files.

Run these commands from the repository root:

```bash
python -m salivary_biomarkers.validate_database
pytest -q tests/test_biomarker_database.py
```

This is an additive starter module. It does not modify the existing CT/radiomics pipeline.
