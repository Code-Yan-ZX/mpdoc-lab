"""Synthetic metadata/source-file tests; no benchmark bodies or model calls."""
import copy
import hashlib
from pathlib import Path
import tempfile
import unittest

from src.t039 import audit


class SourceExchangeAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.cohort, self.candidates, self.reviews = [], [], []
        self.expected_inputs = {}
        for pdf_index in range(40):
            pdf = self.directory / f"synthetic-{pdf_index}.pdf"
            pdf.write_bytes(f"SYNTHETIC IDENTITY FIXTURE {pdf_index}".encode())
            pdf_hash = audit.file_sha256(pdf)
            views = []
            for page in range(1, 6):
                render = self.directory / f"synthetic-{pdf_index}-p{page}.png"
                render.write_bytes(f"SYNTHETIC RENDER IDENTITY {pdf_index}/{page}".encode())
                views.append(dict(page_id=page, pdf_sha256=pdf_hash, render_path=str(render), render_sha256=audit.file_sha256(render)))
            for question_index in range(2):
                sample_id = f"synthetic-{pdf_index}-{question_index}"
                self.cohort.append(dict(sample_id=sample_id, doc_id=f"synthetic-doc-{pdf_index}", pdf_path=str(pdf), pdf_sha256=pdf_hash, total_pages=5, question_sha256=hashlib.sha256(sample_id.encode()).hexdigest(), answer_sha256="a" * 64))
                if pdf_index >= 12 or question_index:
                    continue
                for candidate_page in (3, 4):
                    number = len(self.candidates)
                    profile = dict(bm25=3.0, native_text_status="available", condition_presence=[dict(condition_id="subject", type="entity", text="A business", present=True, rule_evaluable=True), dict(condition_id="time", type="year", text="2024", present=True, rule_evaluable=True), dict(condition_id="metric", type="metric", text="income", present=True, rule_evaluable=True)], all_subject_year_present=True, subject_year_presence_rule_evaluable=True, subject_year_presence_rule_pass=True)
                    candidate = dict(candidate_id=f"candidate-{number}", sample_id=sample_id, pdf_sha256=pdf_hash, pdf_path=str(pdf), reference_page_ids=[1, 2], candidate_page_id=candidate_page, certification_status="unknown", candidate_is_negative=None, native_text_status="available", lexical=copy.deepcopy(profile), reference_lexical={"1": copy.deepcopy(profile), "2": copy.deepcopy(profile)})
                    candidate["lexical"]["bm25"] = 5.0
                    candidate["candidate_sha256"] = audit.canonical_sha256(candidate)
                    self.candidates.append(candidate)
                    packet = self.directory / (candidate["candidate_id"] + "-input.json")
                    packet.write_text("SYNTHETIC PACKET " + candidate["candidate_sha256"])
                    packet_hash = audit.file_sha256(packet)
                    self.expected_inputs[candidate["candidate_id"]] = dict(candidate_sha256=candidate["candidate_sha256"], review_input_path=str(packet), review_input_sha256=packet_hash)
                    for reviewer in ("reviewer-a", "reviewer-b"):
                        judgments = {key: "yes" for key in audit.REQUIRED_YES}
                        judgments.update({key: "yes" if number < 8 else "no" for key in audit.SUBGROUP_FIELDS})
                        self.reviews.append(dict(
                            schema_version=audit.SCHEMA_VERSION, candidate_id=candidate["candidate_id"], candidate_sha256=candidate["candidate_sha256"], reviewer_id=reviewer, review_session_id=f"session-{reviewer}", reviewed_at_utc="2026-10-26T01:00:00Z", review_input_path=str(packet), review_input_sha256=packet_hash, independence=dict(audit.RUBRIC["independence"]), certification_level="full_support_exchange", positive_anchor_page_id=1, shared_context_page_ids=[2], focus_relation=dict(subject="A business", time="2024", metric="income", unit="USD millions", scope="consolidated", polarity="positive"), viewed_pages=[copy.deepcopy(views[p - 1]) for p in (1, 2, candidate_page)], judgments=judgments,
                            positive_witness=dict(page_id=1, quote="A business income for 2024 is 100 million USD.", bbox=[1, 2, 100, 30], relation_explanation="The complete target relation applies; shared context defines consolidated scope."),
                            negative_witness=dict(page_id=candidate_page, quote="B business income for 2024 is 100 million USD.", bbox=[1, 2, 100, 30], relation_explanation="The amount belongs to B. Other A/2024 mentions on the page do not supply A's target income."), answer_repetition_class="ordinary", subgroup_rationale="The same signed amount/unit is attached to a different subject despite both names and years appearing.", notes="Synthetic certification attestations test audit mechanics only.",
                        ))

    def run_audit(self, **changes):
        values = dict(cohort_rows=self.cohort, candidate_rows=self.candidates, review_rows=self.reviews, expected_reviewers=["reviewer-a", "reviewer-b"], expected_review_inputs=self.expected_inputs, started_at="2026-10-26T00:00:00Z", deadline_at="2026-10-27T00:00:00Z", as_of="2026-10-26T02:00:00Z")
        values.update(changes)
        return audit.audit_records(**values)

    def first_pair_reviews(self):
        return self.reviews[:2]

    def test_exact_gate_requires_two_reviews_and_natural_relation_attestations(self):
        report = self.run_audit()
        self.assertTrue(report["passed"], report["integrity_errors"])
        self.assertEqual(report["counts"]["certified_pairs"], 24)
        self.assertEqual(report["counts"]["certified_pdfs"], 12)
        self.assertEqual(report["counts"]["same_answer_pairs"], 8)
        self.assertEqual(report["counts"]["nonlexical_pairs"], 8)
        self.assertEqual(report["kind"], "source_relation_data_feasibility_not_QA_accuracy")

    def test_fewer_than_80_questions_allowed_with_40_pdfs(self):
        report = self.run_audit(cohort_rows=self.cohort[:-1])
        self.assertTrue(report["passed"])
        self.assertTrue(report["gates"]["cohort_question_count"])
        report = self.run_audit(cohort_rows=self.cohort[::2])
        self.assertTrue(report["passed"])
        self.assertEqual(report["counts"]["cohort_questions"], 40)

    def test_81_questions_fail_even_when_pair_counts_pass(self):
        extra = copy.deepcopy(self.cohort[-1])
        extra["sample_id"] = "synthetic-extra"
        report = self.run_audit(cohort_rows=[*self.cohort, extra])
        self.assertFalse(report["passed"])
        self.assertFalse(report["gates"]["cohort_question_cap"])

    def test_missing_second_review_is_unknown_not_negative(self):
        report = self.run_audit(review_rows=self.reviews[1:])
        self.assertFalse(report["passed"])
        self.assertEqual(report["counts"]["unknown_pairs"], 1)
        self.assertEqual(report["counts"]["rejected_pairs"], 0)

    def test_conflicting_review_cannot_be_majority_rescued(self):
        self.reviews[0]["judgments"]["positive_set_supports_target"] = "unknown"
        report = self.run_audit()
        self.assertFalse(report["passed"])
        self.assertEqual(report["decisions"][0]["status"], "unknown")
        third = copy.deepcopy(self.reviews[1])
        third["reviewer_id"] = "reviewer-c"
        report = self.run_audit(review_rows=[*self.reviews, third])
        self.assertFalse(report["gates"]["input_integrity"])

    def test_wrong_focused_occurrence_but_equivalent_support_elsewhere_rejected(self):
        for row in self.first_pair_reviews():
            row["judgments"]["no_equivalent_support_in_candidate"] = "no"
            row["judgments"]["swapped_set_lacks_target_support"] = "no"
            row["notes"] = "The other occurrence on the same page actually supports the target."
        report = self.run_audit()
        self.assertEqual(report["decisions"][0]["status"], "rejected")
        self.assertFalse(report["passed"])

    def test_correct_value_elsewhere_without_applicable_relation_does_not_reject(self):
        for row in self.first_pair_reviews():
            row["notes"] = "Other 100 values were inspected; all belong to other subjects, not the target relation."
        self.assertTrue(self.run_audit()["passed"])

    def test_shared_context_with_equivalent_support_invalidates_swap(self):
        for row in self.first_pair_reviews():
            row["judgments"]["no_equivalent_support_in_shared_context"] = "no"
        self.assertEqual(self.run_audit()["decisions"][0]["status"], "rejected")

    def test_context_needed_but_unresolved_is_unknown(self):
        for row in self.first_pair_reviews():
            row["judgments"]["source_context_sufficient"] = "unknown"
        report = self.run_audit()
        self.assertEqual(report["decisions"][0]["status"], "unknown")
        self.assertEqual(report["counts"]["certified_pairs"], 23)

    def test_nonunique_original_question_is_not_certified(self):
        for row in self.first_pair_reviews():
            row["judgments"]["question_single_value_unique"] = "no"
        self.assertEqual(self.run_audit()["decisions"][0]["status"], "rejected")

    def test_unchecked_units_or_polarity_fail_closed(self):
        for field in ("units_and_scale_checked", "polarity_and_negation_checked"):
            with self.subTest(field=field):
                reviews = copy.deepcopy(self.reviews)
                for row in reviews[:2]:
                    row["judgments"][field] = "unknown"
                self.assertEqual(self.run_audit(review_rows=reviews)["decisions"][0]["status"], "unknown")

    def test_incompatible_units_can_form_pair_but_not_same_answer_subgroup(self):
        for row in self.first_pair_reviews():
            row["judgments"]["signed_value_and_unit_comparable"] = "no"
        report = self.run_audit()
        self.assertEqual(report["counts"]["certified_pairs"], 24)
        self.assertEqual(report["counts"]["same_answer_pairs"], 7)
        self.assertFalse(report["passed"])

    def test_generic_zero_one_collision_alone_does_not_count(self):
        for row in self.first_pair_reviews():
            row["answer_repetition_class"] = "zero_one"
            row["judgments"]["nontrivial_answer_collision"] = "no"
        self.assertEqual(self.run_audit()["counts"]["same_answer_pairs"], 7)

    def test_nontrivial_zero_one_relation_is_retained_and_separately_reported(self):
        for row in self.first_pair_reviews():
            row["answer_repetition_class"] = "zero_one"
        report = self.run_audit()
        self.assertTrue(report["passed"])
        self.assertEqual(report["counts"]["same_answer_low_information_pairs"], 1)

    def test_keyword_all_present_never_automatically_certifies_nonlexical(self):
        for row in self.first_pair_reviews():
            row["judgments"]["not_separable_by_subject_year_presence"] = "unknown"
        report = self.run_audit()
        self.assertEqual(report["counts"]["nonlexical_pairs"], 7)
        self.assertFalse(report["passed"])

    def test_missing_native_text_or_empty_conditions_cannot_fake_nonlexical(self):
        for change in ("missing_native", "empty_conditions", "unevaluable_subject"):
            with self.subTest(change=change):
                candidates = copy.deepcopy(self.candidates)
                reviews = copy.deepcopy(self.reviews)
                if change == "missing_native":
                    candidates[0]["native_text_status"] = "unknown_no_valid_native_text"
                elif change == "empty_conditions":
                    candidates[0]["lexical"]["condition_presence"] = []
                else:
                    candidates[0]["lexical"]["condition_presence"][0]["rule_evaluable"] = False
                candidates[0]["candidate_sha256"] = audit.canonical_sha256(candidates[0])
                expected = copy.deepcopy(self.expected_inputs)
                expected[candidates[0]["candidate_id"]]["candidate_sha256"] = candidates[0]["candidate_sha256"]
                for row in reviews[:2]:
                    row["candidate_sha256"] = candidates[0]["candidate_sha256"]
                report = self.run_audit(candidate_rows=candidates, review_rows=reviews, expected_review_inputs=expected)
                self.assertEqual(report["counts"]["certified_pairs"], 24)
                self.assertEqual(report["counts"]["nonlexical_pairs"], 7)
                self.assertFalse(report["passed"])

    def test_cheap_control_scores_are_reported_without_semantic_labels(self):
        report = self.run_audit()
        self.assertEqual(report["cheap_control_report"]["both_controls_known_pairs"], 24)
        self.assertEqual(report["cheap_control_report"]["bm25_separates"], 0)
        self.assertEqual(report["cheap_control_report"]["presence_separates"], 0)
        self.assertFalse(report["cheap_control_report"]["all_certified_pairs_separated"])
        self.assertEqual(report["decisions"][0]["lexical_controls"]["positive_bm25"], 3.0)

    def test_local_source_relation_only_cannot_count_toward_24(self):
        for row in self.first_pair_reviews():
            row["certification_level"] = "source_relation_only"
        self.assertEqual(self.run_audit()["counts"]["certified_pairs"], 23)

    def test_exchange_page_sets_and_focus_must_agree(self):
        for field, value in (("shared_context_page_ids", []), ("positive_anchor_page_id", 2), ("focus_relation", dict(subject="B", time="2024", metric="income", unit="USD millions", scope="consolidated", polarity="positive"))):
            with self.subTest(field=field):
                reviews = copy.deepcopy(self.reviews)
                reviews[0][field] = value
                self.assertEqual(self.run_audit(review_rows=reviews)["decisions"][0]["status"], "unknown")

    def test_duplicate_pair_alias_cannot_inflate_gate(self):
        duplicate = copy.deepcopy(self.candidates[0])
        duplicate["candidate_id"] = "alias-new-id-same-pair"
        duplicate["candidate_sha256"] = audit.canonical_sha256(duplicate)
        report = self.run_audit(candidate_rows=[*self.candidates, duplicate])
        self.assertFalse(report["gates"]["input_integrity"])
        self.assertEqual(report["counts"]["certified_pairs"], 24)

    def test_changed_candidate_source_or_render_is_not_countable(self):
        self.candidates[0]["proposal_tags"] = ["changed after review"]
        report = self.run_audit()
        self.assertFalse(report["passed"])
        self.assertEqual(report["counts"]["certified_pairs"], 23)

    def test_render_file_tamper_blocks_and_uncertifies_affected_pair(self):
        path = self.first_pair_reviews()[0]["viewed_pages"][-1]["render_path"]
        Path(path).write_bytes(b"TAMPERED")
        report = self.run_audit()
        self.assertFalse(report["passed"])
        self.assertEqual(report["counts"]["certified_pairs"], 23)

    def test_reviewer_identity_or_session_reuse_is_blocked(self):
        self.reviews[1]["review_session_id"] = self.reviews[0]["review_session_id"]
        self.assertFalse(self.run_audit()["gates"]["input_integrity"])

    def test_viewing_highlights_only_or_missing_context_page_is_unknown(self):
        self.reviews[0]["viewed_pages"] = self.reviews[0]["viewed_pages"][:1]
        self.assertEqual(self.run_audit()["decisions"][0]["status"], "unknown")

    def test_duplicate_same_reviewer_cannot_replace_old_judgment(self):
        self.assertFalse(self.run_audit(review_rows=[*self.reviews, self.reviews[0]])["gates"]["input_integrity"])

    def test_different_question_or_packet_hash_cannot_be_substituted(self):
        for row in self.first_pair_reviews():
            row["review_input_sha256"] = "f" * 64
        report = self.run_audit()
        self.assertEqual(report["counts"]["certified_pairs"], 23)
        self.assertEqual(report["decisions"][0]["status"], "unknown")

    def test_template_contains_no_certification_or_assumed_page_viewing(self):
        packet = self.expected_inputs[self.candidates[0]["candidate_id"]]
        row = audit.make_review_template(candidate_id=self.candidates[0]["candidate_id"], candidate_sha256=self.candidates[0]["candidate_sha256"], reviewer_id="reviewer-a", review_session_id="session-a", focus_relation=self.reviews[0]["focus_relation"], **{k: packet[k] for k in ("review_input_path", "review_input_sha256")})
        self.assertEqual(row["viewed_pages"], [])
        self.assertEqual(row["certification_level"], "unknown")
        self.assertEqual(set(row["judgments"].values()), {"unknown"})

    def test_deadline_and_review_timestamps_are_enforced(self):
        self.assertFalse(self.run_audit(as_of="2026-10-27T00:00:01Z")["passed"])
        self.assertFalse(self.run_audit(deadline_at="2026-10-28T00:00:00Z")["passed"])
        self.reviews[0]["reviewed_at_utc"] = "2026-10-26T03:00:00Z"
        self.assertEqual(self.run_audit()["decisions"][0]["status"], "unknown")

    def test_boolean_or_zero_physical_page_is_invalid(self):
        for page in (True, 0):
            with self.subTest(page=page):
                candidates = copy.deepcopy(self.candidates)
                candidates[0]["candidate_page_id"] = page
                candidates[0]["candidate_sha256"] = audit.canonical_sha256(candidates[0])
                self.assertFalse(self.run_audit(candidate_rows=candidates)["passed"])


if __name__ == "__main__":
    unittest.main()
