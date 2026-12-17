"""Lightweight validation rules for biomarker records."""
REQUIRED_FIELDS = {
    "biomarker_id",
    "protein_name",
    "gene_symbol",
    "uniprot_accession",
    "organism",
    "sample_matrix",
    "candidate_origin",
    "evidence_category",
    "evidence_status",
    "notes",
}


def validate_record(record: dict) -> list[str]:
    errors = []
    missing = sorted(REQUIRED_FIELDS - set(record))
    if missing:
        errors.append(f"Missing required fields: {', '.join(missing)}")
    if record.get("organism") != "Homo sapiens":
        errors.append("This initial database expects human protein records.")
    if not isinstance(record.get("sample_matrix"), list) or not record.get("sample_matrix"):
        errors.append("sample_matrix must be a non-empty list.")
    if record.get("evidence_status") == "clinically_validated":
        errors.append("Do not mark a candidate clinically validated without documented clinical validation.")
    return errors
