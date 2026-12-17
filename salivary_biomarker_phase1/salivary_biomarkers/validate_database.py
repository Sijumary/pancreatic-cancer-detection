"""Run structural checks on the salivary biomarker database."""
from salivary_biomarkers.biomarker_database import load_biomarkers
from salivary_biomarkers.biomarker_schema import validate_record


def main() -> int:
    records = load_biomarkers()
    seen_ids = set()
    seen_genes = set()
    failures = []

    for index, record in enumerate(records, start=1):
        failures.extend(
            f"Record {index} ({record.get('gene_symbol', 'unknown')}): {error}"
            for error in validate_record(record)
        )
        biomarker_id = record.get("biomarker_id")
        gene_symbol = record.get("gene_symbol")
        if biomarker_id in seen_ids:
            failures.append(f"Duplicate biomarker_id: {biomarker_id}")
        if gene_symbol in seen_genes:
            failures.append(f"Duplicate gene_symbol: {gene_symbol}")
        seen_ids.add(biomarker_id)
        seen_genes.add(gene_symbol)

    if failures:
        print("\\n".join(failures))
        return 1

    print(f"Validated {len(records)} biomarker records.")
    print("Candidates:", ", ".join(sorted(seen_genes)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
