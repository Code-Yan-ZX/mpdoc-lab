"""Critical local checks for T014 identity, replay, and paired statistics; no APIs."""

import unittest

from analyze import accuracy, correct, paired
from common import identity, unique_index
from prepare_inputs import restore_without_consolidation


class LocalChecks(unittest.TestCase):
    def test_full_identity_preserves_duplicate_questions(self):
        rows = [{"doc_id": "d", "question": "q", "evidence_pages": pages} for pages in ([97], [])]
        self.assertEqual(len(unique_index(rows)), 2)
        self.assertEqual(identity({"input": {"doc_id": "d", "question": "q", "evidence_pages": [5, 3]}}), ("d", "q", (3, 5)))
        with self.assertRaises(ValueError):
            unique_index(rows + [rows[0]])

    def test_restore_uses_stored_qa_and_keeps_na_postprocessing(self):
        row = {"gt_answer": "GT MUST NEVER BE USED", "final_answer": "new consolidated answer",
               "rounds": [{"answer": "stored unparsed QA", "response_type": "original", "ledger": {"confirmed_evidence": [{"fact": "other text"}]}}]}
        self.assertEqual(restore_without_consolidation(row), ("stored unparsed QA", "original"))
        row["rounds"][-1] = {"answer": "cannot determine", "response_type": "not_answerable",
                              "ledger": {"sufficiency": "insufficient", "question_type": "unanswerable_check"}}
        self.assertEqual(restore_without_consolidation(row), ("Not answerable", "not_answerable_confirmed"))

    def test_last_successful_qa_survives_a_failed_later_call(self):
        row = {"rounds": [{"answer": "previous answer", "response_type": "answer", "ledger": {}},
                          {"error": "later call failed", "pages": [1, 2]}]}
        self.assertEqual(restore_without_consolidation(row), ("previous answer", "answer"))

    def test_errors_and_minus_one_stay_in_denominator(self):
        rows = {i: row for i, row in enumerate([{"score": 1}, {"score": -1}, {"score": 1, "error": "failed"}, {"score": 0}])}
        self.assertEqual([correct(row) for row in rows.values()], [1, 0, 0, 0])
        metric = accuracy(rows, rows)
        self.assertEqual((metric["n_expected"], metric["n_evaluated"], metric["correct"], metric["accuracy_pct"]), (4, 4, 1, 25.))
        self.assertIsNone(accuracy(rows, set(rows) | {9})["accuracy_pct"])

    def test_identical_arms_have_zero_width_paired_interval(self):
        rows = {i: {"score": score} for i, score in enumerate([1, 0, 1, 0, 1, 1])}
        result = paired(rows, rows, rows, resamples=10000)
        self.assertEqual(result["paired_bootstrap_ci95_pp"], [0., 0.])
        self.assertEqual(result["mcnemar_exact_p"], 1.)

    def test_mcnemar_and_aligned_differences(self):
        a = {i: {"score": score} for i, score in enumerate([1, 1, 1, 0])}
        b = {i: {"score": score} for i, score in reversed(list(enumerate([0, 0, 0, 1])))}
        result = paired(a, b, a, resamples=1000)
        self.assertEqual((result["wins"], result["losses"], result["delta_pp"]), (3, 1, 50.))
        self.assertEqual(result["mcnemar_exact_p"], .625)


if __name__ == "__main__":
    unittest.main()
