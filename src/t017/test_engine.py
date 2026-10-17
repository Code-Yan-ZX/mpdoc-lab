"""CPU regressions for wiring and provenance gates, never an accuracy judge."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.t017.engine import bm25_rank, check_calculation, parse_final, parse_selection, parse_state, run
from src.t017.prompts import final_prompt, grounding_prompt


def fact(page, text="observed revenue", **overrides):
    row = {"id": "f1", "page": page, "statement": text, "quote": "Revenue 20",
           "entity": "Acme", "year": "2022", "metric": "Revenue", "value": "20", "unit": "USD", "basis": "annual"}
    return dict(row, **overrides)


def state(page, query="missing revenue 2022"):
    return {"facts": [fact(page)], "constraints": [], "missing": ["2022 revenue"],
            "conflicts": [], "next_query": query, "sufficient": True}


def final(page, answer="20", revise=True, **overrides):
    row = {"facts": [fact(page)], "answer": answer, "revise": revise,
           "supporting_pages": [page], "reason": "new revenue observation", "missing": [],
           "conflicts": [], "status": "found"}
    return dict(row, **overrides)


class EngineTests(unittest.TestCase):
    def test_read_page_and_quote_filter_is_not_independent_verification(self):
        obj = state(1)
        obj["facts"] += [fact(9), fact(1, quote=""), fact(1, "second observation")]
        parsed = parse_state("<think>{bad}</think>```json\n" + json.dumps(obj) + "\n```", [1])
        self.assertTrue(parsed["parse_valid"])
        self.assertEqual(len(parsed["facts"]), 2)
        self.assertEqual({r["reason"] for r in parsed["rejected_facts"]},
                         {"citation_not_in_read_pages", "missing_visible_quote"})
        self.assertIn("not independent", parsed["provenance_check"])

    def test_malformed_json_is_not_repaired(self):
        parsed = parse_state('{"facts": [], "next_query": "query",}', [1])
        self.assertFalse(parsed["parse_valid"])
        self.assertEqual(parsed["facts"], [])
        self.assertFalse(parsed["sufficient"])

    def test_last_complete_selection_and_rank_fallback(self):
        candidates = [{"page": 3}, {"page": 4}, {"page": 5}]
        parsed = parse_selection("<think><selected_pages>9</selected_pages></think>"
                                 "<selected_pages>3</selected_pages>\n<selected_pages>4, 5</selected_pages>",
                                 candidates, 2)
        self.assertEqual(parsed["selected_pages"], [4, 5])
        self.assertFalse(parsed["fallback"])
        invalid = parse_selection("<selected_pages>3, 9</selected_pages>", candidates, 2)
        self.assertEqual(invalid["selected_pages"], [3, 4])
        self.assertTrue(invalid["fallback"])

    def test_only_new_page_support_can_revise_and_baseline_bytes_survive(self):
        baseline = "  old answer\n"
        self.assertEqual(parse_final(json.dumps(final(1)), [1, 2], [2], baseline)["answer"], baseline)
        self.assertEqual(parse_final(json.dumps(final(9)), [1, 2], [2], baseline)["answer"], baseline)
        self.assertEqual(parse_final(json.dumps(final(2, facts=[fact(2, quote="")])), [1, 2], [2], baseline)["answer"], baseline)
        supported = parse_final(json.dumps(final(2)), [1, 2], [2], baseline)
        self.assertTrue(supported["revised"])
        self.assertEqual(supported["answer"], "20")
        na = parse_final(json.dumps(final(2, "not answerable.")), [1, 2], [2], baseline)
        self.assertEqual(na["answer"], "Not answerable")

    def test_bm25_query_changes_ranking_and_stable_ties(self):
        summaries = {1: "revenue annual", 2: "employee count", 3: "revenue annual"}
        self.assertEqual(bm25_rank("employee", summaries)[0]["page"], 2)
        self.assertEqual([r["page"] for r in bm25_rank("annual revenue", summaries)][:2], [1, 3])

    def test_malformed_final_fields_preserve_baseline(self):
        result = parse_final(json.dumps(final(2, answer=None, supporting_pages=None)), [1, 2], [2], "baseline")
        self.assertFalse(result["parse_valid"])
        self.assertEqual(result["answer"], "baseline")

    def test_no_revision_empty_answer_preserves_string_or_historical_list(self):
        for baseline in ("  long baseline\n", ["historical query", "followup"]):
            with self.subTest(baseline=baseline):
                result = parse_final(json.dumps(final(2, answer="", revise=False)), [1, 2], [2], baseline)
                self.assertTrue(result["parse_valid"])
                self.assertEqual(result["answer"], baseline)

    def test_shared_arithmetic_check_rejects_disagreement_without_replacing_number(self):
        bad = final(2, answer="30", calculation={"expression": "10 + 10", "result": 30})
        result = parse_final(json.dumps(bad), [1, 2], [2], "baseline")
        self.assertEqual(result["answer"], "baseline")
        self.assertEqual(result["proposed_answer"], "30")
        self.assertFalse(result["calculation_check"]["valid"])
        good = final(2, calculation={"expression": "(-5 + 15) * 4 / 2", "result": 20.00000001})
        self.assertTrue(parse_final(json.dumps(good), [1, 2], [2], "baseline")["revised"])
        self.assertFalse(check_calculation(None)["checked"])

    def test_arithmetic_ast_forbids_calls_names_power_zero_division_nonfinite(self):
        for expression in ("sum([1, 2])", "value + 1", "2 ** 3", "1 / 0", "1e309", "True + 1", "1e308 * 1e308"):
            with self.subTest(expression=expression):
                self.assertFalse(check_calculation({"expression": expression, "result": 3})["valid"])
        self.assertFalse(check_calculation({"expression": "1", "result": float("inf")})["valid"])
        self.assertFalse(check_calculation({"expression": "1", "result": float("nan")})["valid"])
        self.assertFalse(check_calculation({"expression": "1", "result": True})["valid"])

    def test_reported_precision_accepts_rounded_ratio_but_rejects_wrong_last_digit(self):
        expression = "24576 / ((6854 + 7367) / 2)"
        rounded = check_calculation({"expression": expression, "result": 3.46})
        self.assertTrue(rounded["valid"])
        self.assertEqual(rounded["validation_mode"], "reported_precision_rounding")
        self.assertEqual(rounded["rounding_quantum"], "0.01")
        self.assertEqual(rounded["rounded_evaluated_result"], "3.46")
        self.assertIn("does not verify question-required precision", rounded["scope"])
        for wrong in (3.44, 3.45, 3.47):
            with self.subTest(wrong=wrong):
                self.assertFalse(check_calculation({"expression": expression, "result": wrong})["valid"])
        proposal = final(2, answer="3.46", calculation={"expression": expression, "result": 3.46})
        accepted = parse_final(json.dumps(proposal), [1, 2], [2], "baseline")
        self.assertTrue(accepted["revised"])
        self.assertEqual(accepted["answer"], "3.46")
        self.assertEqual(accepted["reported"]["calculation"]["result"], 3.46)

    def test_reported_precision_half_up_positive_negative_and_whole_numbers(self):
        for expression, claimed in (("1.225", 1.23), ("-1.225", -1.23), ("2.5", 3), ("-2.5", -3)):
            with self.subTest(expression=expression, claimed=claimed):
                result = check_calculation({"expression": expression, "result": claimed})
                self.assertTrue(result["valid"])
                self.assertEqual(result["validation_mode"], "reported_precision_rounding")
        for expression, claimed in (("1.225", 1.22), ("-1.225", -1.22), ("2.5", 2), ("-2.5", -2)):
            with self.subTest(expression=expression, claimed=claimed):
                self.assertFalse(check_calculation({"expression": expression, "result": claimed})["valid"])
        exact = check_calculation({"expression": "10 + 10", "result": 20})
        self.assertTrue(exact["valid"])
        self.assertEqual(exact["validation_mode"], "exact")
        self.assertIsNone(exact["rounding_quantum"])
        self.assertIsNone(check_calculation(None)["validation_mode"])

    def test_reported_precision_rounding_is_bounded_to_twelve_decimal_places(self):
        within = check_calculation({"expression": "2.3456789012344e-6", "result": 0.000002})
        self.assertTrue(within["valid"])
        self.assertEqual(within["validation_mode"], "reported_precision_rounding")
        beyond = check_calculation({"expression": "0.1", "result": 0.1234567890123})
        self.assertFalse(beyond["valid"])
        self.assertEqual(beyond["validation_mode"], "exact")
        self.assertIsNone(beyond["rounding_quantum"])

    def test_fixed_complete_cycles_forward_query_and_new_pages_to_final(self):
        requests = []
        outputs = iter([json.dumps(state(1)), "<selected_pages>7, 8</selected_pages>",
                        json.dumps(state(7, "specific footnote")), "bad format", json.dumps(final(9))])

        def images(pages, prompt):
            ordered = sorted(pages)
            return prompt, ordered, [{"page": p, "sha256": f"hash{p}"} for p in ordered]

        def call(content, stage, budget, pages, hashes):
            requests.append((content, stage, budget, pages))
            return next(outputs), {"usage": {"total_tokens": 20}, "finish_reason": "stop"}

        result = run("s1", "Question", "doc.pdf", "baseline", [1, 2],
                     {p: "specific footnote" if p == 9 else "missing revenue 2022" if p in [7, 8] else "other" for p in range(1, 11)},
                     10, call, images, candidate_pages=[1, 2, 7, 8, 9, 10])
        self.assertEqual([r[1] for r in requests], ["grounding", "selection", "grounding", "selection", "final"])
        self.assertEqual([r[2] for r in requests], [2400, 1000, 2400, 1000, 2000])
        self.assertEqual(requests[2][3], [1, 2, 7, 8])
        self.assertIn('"next_query": "specific footnote"', requests[3][0])
        self.assertEqual(result["rounds"][1]["selected_pages"][0], 9)
        self.assertIn(9, requests[-1][3])
        self.assertTrue(all(row["would_stop"] for row in result["rounds"]))
        self.assertEqual(result["final_answer"], "20")
        self.assertEqual(result["completed_rounds"], 2)
        self.assertEqual([r["page"] for r in result["rounds"][0]["selected_page_read_mapping"]], [7, 8])
        self.assertEqual(result["rounds"][1]["selected_page_read_stage"], "final")

    def test_empty_legacy_images_and_exhaustion_still_finalize(self):
        seen = []

        def images(pages, prompt):
            return prompt, sorted(pages), [{"page": p, "sha256": f"hash{p}"} for p in sorted(pages)]

        def call(content, stage, budget, pages, hashes):
            seen.append((stage, pages))
            if stage == "grounding":
                return json.dumps(dict(state(1), facts=[])), {}
            if stage == "selection":
                return "<selected_pages>1</selected_pages>", {}
            return json.dumps(final(1)), {}

        result = run("empty", "Q", "doc.pdf", "baseline", [], {1: "revenue"}, 1, call, images,
                     candidate_pages=[1])
        self.assertEqual(seen, [("grounding", []), ("selection", []), ("final", [1])])
        self.assertEqual(result["stop_reason"], "all_document_pages_read")
        self.assertEqual(result["completed_rounds"], 1)

    def test_policies_share_final_treatment(self):
        self.assertNotIn("necessary operands", grounding_prompt("generic", "Q", "A", [1], None, 1))
        self.assertIn("necessary operands", grounding_prompt("constraint", "Q", "A", [1], None, 1))
        self.assertIn("revise=true", final_prompt("Q", "A", [1], [], None, "budget_exhausted"))

    def test_image_order_mismatch_is_fatal(self):
        def images(pages, prompt):
            return prompt, [1, 2], [{"page": 2, "sha256": "x"}, {"page": 1, "sha256": "y"}]
        with self.assertRaisesRegex(ValueError, "mapping differs"):
            run("s", "Q", "d", "A", [1, 2], {3: "summary"}, 3, lambda *a: ("", {}), images)


if __name__ == "__main__":
    unittest.main()
