import unittest

from salivary_biomarkers.biomarker_database import (
    get_biomarker,
    list_candidate_genes,
    load_biomarkers,
)
from salivary_biomarkers.biomarker_schema import validate_record


class TestBiomarkerDatabase(unittest.TestCase):
    def test_expected_candidate_count(self):
        self.assertEqual(len(load_biomarkers()), 5)

    def test_candidate_genes(self):
        self.assertEqual(
            set(list_candidate_genes()),
            {"KRT14", "LPO", "KRT16", "KRT17", "PPIB"},
        )

    def test_case_insensitive_lookup(self):
        self.assertEqual(get_biomarker("krt14")["uniprot_accession"], "P02533")

    def test_all_records_pass_schema(self):
        for record in load_biomarkers():
            self.assertEqual(validate_record(record), [])

    def test_krt16_accession_discrepancy_is_preserved(self):
        record = get_biomarker("KRT16")
        self.assertEqual(record["publication_reported_accession"], "P08730")
        self.assertEqual(record["uniprot_accession"], "P08779")


if __name__ == "__main__":
    unittest.main()
