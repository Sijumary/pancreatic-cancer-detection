"""Load and query the curated salivary biomarker research database.

This module stores literature candidates; it does not make clinical predictions.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


DEFAULT_DATABASE = (
    Path(__file__).resolve().parents[1]
    / "data" / "saliva" / "biomarkers.json"
)


def load_biomarkers(path: str | Path = DEFAULT_DATABASE) -> list[dict[str, Any]]:
    """Load biomarker records from a JSON file."""
    source = Path(path)
    with source.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError("Biomarker database must contain a JSON list.")
    return records


def get_biomarker(gene_symbol: str, path: str | Path = DEFAULT_DATABASE) -> dict[str, Any]:
    """Return one biomarker by gene symbol, case-insensitively."""
    target = gene_symbol.strip().upper()
    for record in load_biomarkers(path):
        if record.get("gene_symbol", "").upper() == target:
            return record
    raise KeyError(f"No biomarker found for gene symbol: {gene_symbol}")


def list_candidate_genes(path: str | Path = DEFAULT_DATABASE) -> list[str]:
    """Return the candidate gene symbols in database order."""
    return [record["gene_symbol"] for record in load_biomarkers(path)]
