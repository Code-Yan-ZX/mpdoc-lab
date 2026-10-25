"""Synthetic opportunity-bound invariants; no real documents or model calls."""
import copy
import unittest

from src.t039 import mine
from src.t039 import opportunity_bound as bound


def fixture(*, readable_anchors=40, invalid_reference_case=False):
    identities, cases, flat = [], [], []
    question = "What was Alpha business income in 2024?"
    for i in range(40):
        pdf_hash = mine.digest({"synthetic_pdf": i})
        identity = dict(sample_id=f"synthetic-{i}", pdf_sha256=pdf_hash, question_sha256=mine.digest(question), total_pages=6)
        identities.append(identity)
        public = dict(identity, question=question, eligibility={"explicit_conditions": [{"type": "entity", "text": "Alpha business"}, {"type": "year", "text": "2024"}, {"type": "metric", "text": "income"}]})
        labels = dict(identity, answer=100, evidence_pages_1based=[1, 2])
        if invalid_reference_case and i == 0:
            labels["evidence_pages_1based"] = [0]
        texts = ["Alpha business income in 2024 was 100 million dollars.", "Alpha business income for 2024.", "Alpha business income 2024 recorded 100.", "Other business income 2024 recorded 100.", "Alpha business income 2024 recorded 300.", "Alpha business income 2024 existed."]
        pages = []
        for p, text in enumerate(texts, 1):
            native = "available"
            if p <= 2 and i >= readable_anchors:
                text, native = "", "unknown_no_valid_native_text"
            span_id = f"p{p}:s0"
            pages.append(dict(page_1based=p, width=100, height=100, text=text, native_text_status=native, spans=[dict(span_id=span_id, text=text, bbox=[1, 1, 99, 20], source_valid=bool(text))], lines=[[span_id]]))
        case = mine.mine_case(public, labels, dict(pdf_path="synthetic.pdf", pdf_sha256=pdf_hash, pages=pages))
        cases.append(case)
        flat.extend(case["candidates"])
    return identities, cases, flat


class OpportunityBoundTests(unittest.TestCase):
    def test_potential_is_not_semantic_certification(self):
        identities, cases, flat = fixture()
        report = bound.analyze_records(identities, cases, flat)
        self.assertTrue(report["input_integrity_passed"], report["errors"])
        self.assertGreaterEqual(report["counts"]["nonlexical_possible_pair_upper_bound"], 8)
        self.assertFalse(report["mechanical_stop_supported"])
        self.assertEqual(report["status"], "OPPORTUNITY_REMAINS_NO_SEMANTIC_CONCLUSION")

    def test_multiple_possible_anchors_never_multiply_pair_count(self):
        identities, cases, flat = fixture(readable_anchors=1)
        report = bound.analyze_records(identities, cases, flat)
        possible = [p for p in report["opportunities"] if p["possible_for_frozen_nonlexical_gate"]]
        self.assertTrue(any(len(p["eligible_annotated_anchor_pages"]) == 2 for p in possible))
        self.assertEqual(report["counts"]["nonlexical_possible_pair_upper_bound"], len(possible))
        self.assertLess(report["counts"]["nonlexical_possible_pair_upper_bound"], 8)
        self.assertTrue(report["mechanical_stop_supported"])

    def test_absent_answer_literal_does_not_remove_opportunity(self):
        identities, cases, flat = fixture(readable_anchors=1)
        report = bound.analyze_records(identities, cases, flat)
        possibilities = {(p["sample_id"], p["candidate_page_id"]) for p in report["opportunities"] if p["possible_for_frozen_nonlexical_gate"]}
        without_answer = {(c["sample_id"], c["candidate_page_id"]) for case in cases for c in case["candidates"] if not c["lexical"]["answer_literal_hits"]}
        self.assertTrue(possibilities & without_answer)

    def test_unknown_native_text_is_only_unmeasurable_for_this_gate(self):
        identities, cases, flat = fixture(readable_anchors=0)
        report = bound.analyze_records(identities, cases, flat)
        self.assertTrue(report["mechanical_stop_supported"])
        self.assertEqual(report["counts"]["nonlexical_possible_pair_upper_bound"], 0)
        self.assertTrue(any("does not establish absence" in text for text in report["limitations"]))

    def test_invalid_reference_case_remains_in_full_denominator(self):
        identities, cases, flat = fixture(invalid_reference_case=True)
        report = bound.analyze_records(identities, cases, flat)
        self.assertTrue(report["input_integrity_passed"], report["errors"])
        self.assertEqual(report["counts"]["cohort_questions"], 40)
        self.assertEqual(report["counts"]["case_outputs"], 40)
        self.assertEqual(report["counts"]["unknown_reference_cases"], 1)

    def test_missing_case_never_certifies_early_stop(self):
        identities, cases, flat = fixture(readable_anchors=0)
        report = bound.analyze_records(identities, cases[1:], flat[4:])
        self.assertFalse(report["input_integrity_passed"])
        self.assertFalse(report["mechanical_stop_supported"])

    def test_slot_tamper_or_fifth_candidate_blocks_certificate(self):
        identities, cases, flat = fixture(readable_anchors=0)
        cases[0]["candidates"][0]["selection_slot"] = "unregistered"
        report = bound.analyze_records(identities, cases, flat)
        self.assertFalse(report["input_integrity_passed"])
        self.assertFalse(report["mechanical_stop_supported"])

    def test_missing_anchor_measurement_is_not_counted_as_zero_and_stopped(self):
        identities, cases, flat = fixture(readable_anchors=0)
        candidate = cases[0]["candidates"][0]
        candidate["reference_lexical"]["1"].pop("condition_presence")
        candidate["candidate_sha256"] = mine.digest({k: v for k, v in candidate.items() if k != "candidate_sha256"})
        report = bound.analyze_records(identities, cases, flat)
        self.assertFalse(report["input_integrity_passed"])
        self.assertFalse(report["mechanical_stop_supported"])

    def test_changed_profile_hash_or_flattened_file_detected(self):
        identities, cases, flat = fixture()
        changed = copy.deepcopy(flat)
        changed[0]["lexical"]["all_subject_year_present"] = False
        report = bound.analyze_records(identities, cases, changed)
        self.assertFalse(report["input_integrity_passed"])

    def test_incomplete_all_page_ranking_blocks_opportunity_claim(self):
        identities, cases, flat = fixture()
        cases[0]["lexical_page_ranking"].pop()
        report = bound.analyze_records(identities, cases, flat)
        self.assertFalse(report["input_integrity_passed"])


if __name__ == "__main__":
    unittest.main()
