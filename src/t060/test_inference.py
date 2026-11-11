"""CPU tests of source dependence, acquisition, marginalization, and budgets."""
import copy
import json
import math
import unittest

from src.t060.inference import (aggregate_parses, canonical_number,
    choose_evidence_page, diverse_pairs, page_pool, provenance_groups, run)


CASE = {"sample_id": "synthetic", "doc_id": "synthetic", "question": "What is revenue in 2024?",
        "pdf_path": "/never/opened.pdf", "n_pages": 5, "candidate_pages": [1, 2, 3, 4, 5],
        "summaries": {"1": "revenue 2024 summary", "2": "revenue 2024 forecast",
                      "3": "revenue 2024 15 percent", "4": "revenue 2024 appendix",
                      "5": "revenue 2024 chart"}, "split": "synthetic"}


def response(parsed, request_id="fake"):
    return {"parsed": parsed, "text": json.dumps(parsed), "finish_reason": "stop",
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            "request_id": request_id}


class FakeAPI:
    def __init__(self):
        self.calls = []

    def ask(self, case, stage, prompt, pages, images=None, max_tokens=2048, temperature=0):
        self.calls.append({"stage": stage, "prompt": prompt, "pages": pages[:],
                           "max_tokens": max_tokens, "temperature": temperature})
        if stage.startswith("i1_sample"):
            return response({"answer": "15%", "evidence": [{"page": pages[0],
                "locator": "revenue / 2024", "value": "15%"}], "missing": ""}, stage)
        if stage == "i2_prepare":
            return response({"candidates": [{"answer": "15%", "evidence_terms": ["15 percent"]},
                {"answer": "30%", "evidence_terms": ["30 percent"]}]}, stage)
        if stage == "i4_parse":
            return response({"parses": parses()}, stage)
        return response({"answer": "15%"}, stage)


def parses():
    # The most likely individual interpretation is wrong in this synthetic
    # construction; two distinct parses support the same normalized value.
    return [
        {"page": 1, "interpretation": "row A is target", "answer": "30%",
         "log_weight": math.log(.40), "numeric": {"value": "30", "unit": "%"}},
        {"page": 1, "interpretation": "row B and percentage header", "answer": "15%",
         "log_weight": math.log(.35), "numeric": {"value": "15", "unit": "percent"}},
        {"page": 2, "interpretation": "ratio from numerator and denominator", "answer": "0.15",
         "log_weight": math.log(.25), "numeric": {"value": "0.15", "unit": "fraction"}},
    ]


class SourceDiversityTests(unittest.TestCase):
    def test_repeated_source_with_different_readings_is_one_dependency(self):
        candidates = [{"answer": answer, "pages": [1, 2], "evidence": [
            {"page": 1, "locator": "Revenue / 2024", "value": answer}]} for answer in ("30", "15", "30")]
        groups = provenance_groups(candidates)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["candidate_indices"], [0, 1, 2])
        self.assertNotIn("value", groups[0])

    def test_repeated_claims_inside_one_candidate_do_not_add_votes(self):
        candidate = {"pages": [1], "evidence": [{"page": 1, "locator": "cell"}] * 3}
        self.assertEqual(provenance_groups([candidate])[0]["candidate_indices"], [0])

    def test_fabricated_unobserved_source_not_grouped(self):
        self.assertEqual(provenance_groups([{"pages": [1], "evidence": [
            {"page": 99, "locator": "cell"}]}]), [])

    def test_diverse_has_same_exposures_and_covers_more_sources(self):
        bundles = diverse_pairs(CASE, page_pool(CASE))
        self.assertEqual(bundles[0], [1, 2])
        self.assertEqual(sum(map(len, bundles)), 6)
        self.assertEqual(len({p for pair in bundles for p in pair}), 5)
        self.assertEqual(len({tuple(pair) for pair in bundles}), 3)

    def test_small_document_degenerates_explicitly(self):
        small = dict(CASE, n_pages=1, candidate_pages=[1])
        self.assertEqual(diverse_pairs(small, [1]), [[1], [1], [1]])


class AcquisitionTests(unittest.TestCase):
    def test_disagreement_changes_the_actual_selected_page(self):
        candidates = [{"answer": "15%", "evidence_terms": ["15 percent"]},
                      {"answer": "30%", "evidence_terms": ["30 percent"]}]
        plain, _ = choose_evidence_page(CASE, candidates, discriminate=False)
        selected, trace = choose_evidence_page(CASE, candidates, discriminate=True)
        self.assertEqual(plain, 1)
        self.assertEqual(selected, 3)
        self.assertFalse(trace["is_calibrated_voi"])

    def test_candidate_agreement_falls_back_explicitly(self):
        selected, trace = choose_evidence_page(CASE, [{"answer": "15"}, {"answer": "15"}], discriminate=True)
        self.assertEqual(selected, 1)
        self.assertTrue(trace["discrimination_unavailable"])

    def test_page_bounds_and_boolean_are_rejected(self):
        case = dict(CASE, candidate_pages=[0, -1, True, 6, 2, 2, 5, 1])
        self.assertEqual(page_pool(case), [2, 5, 1])
        selected, _ = choose_evidence_page(case, [], discriminate=True)
        self.assertIn(selected, [2, 5, 1])
        with self.assertRaisesRegex(ValueError, "no_valid"):
            choose_evidence_page(dict(CASE, candidate_pages=[999]), [], discriminate=True)

    def test_term_matching_does_not_confuse_15_and_150(self):
        case = dict(CASE, summaries={"1": "revenue 2024 150 percent", "2": "revenue 2024 15 percent"})
        candidates = [{"answer": "15", "evidence_terms": ["15"]},
                      {"answer": "30", "evidence_terms": ["30"]}]
        selected, _ = choose_evidence_page(case, candidates, discriminate=True)
        self.assertEqual(selected, 2)


class ParseMarginalizationTests(unittest.TestCase):
    def test_map_and_marginal_make_different_decisions(self):
        early = aggregate_parses(parses(), marginal=False, allowed_pages=[1, 2])
        late = aggregate_parses(parses(), marginal=True, allowed_pages=[1, 2])
        self.assertEqual(early["answer"], "30%")
        self.assertEqual(late["answer"], "15%")
        self.assertAlmostEqual(max(g["probability"] for g in late["answer_masses"]), .6)

    def test_unit_and_scale_conversion_and_currency_separation(self):
        self.assertEqual(canonical_number("15", "%"), canonical_number("1500", "bps"))
        self.assertEqual(canonical_number("1.5", "USD", "million"), canonical_number("1,500,000", "$"))
        self.assertNotEqual(canonical_number("15", "USD"), canonical_number("15", "EUR"))
        self.assertNotEqual(canonical_number("15", "number"), canonical_number("15", "%"))
        self.assertEqual(canonical_number("(5)", "number"), ("number", "-5"))

    def test_log_weights_are_shift_invariant_and_stable(self):
        values = parses()
        for item in values:
            item["log_weight"] += 10000
        result = aggregate_parses(values, marginal=True, allowed_pages=[1, 2])
        self.assertEqual(result["answer"], "15%")
        self.assertAlmostEqual(sum(g["probability"] for g in result["answer_masses"]), 1)

    def test_duplicate_interpretation_does_not_create_marginal_mass(self):
        values = parses()
        values[2] = copy.deepcopy(values[1])
        result = aggregate_parses(values, marginal=True, allowed_pages=[1, 2])
        self.assertEqual(result["answer"], "30%")
        self.assertEqual(result["rejected_parses"][0]["reason"], "duplicate_interpretation")

    def test_uniform_control_ignores_plausibility_weights(self):
        values = parses()
        for item, weight in zip(values, (.8, .1, .1)):
            item["log_weight"] = math.log(weight)
        weighted = aggregate_parses(values, marginal=True, allowed_pages=[1, 2])
        uniform = aggregate_parses(values, marginal=True, uniform=True, allowed_pages=[1, 2])
        self.assertEqual(weighted["answer"], "30%")
        self.assertEqual(uniform["answer"], "15%")
        self.assertEqual(uniform["weight_semantics"], "uniform_over_unique_interpretations")

    def test_invalid_and_nonfinite_parse_fails_closed(self):
        for bad in ("NaN", "__import__('os').system('false')", "1,5"):
            with self.assertRaises(ValueError):
                canonical_number(bad, "number")
        values = parses()
        values[1]["log_weight"] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid_local_parses"):
            aggregate_parses(values, marginal=True, allowed_pages=[1, 2])
        with self.assertRaisesRegex(ValueError, "parse_page_not_observed"):
            aggregate_parses(parses(), marginal=True, allowed_pages=[1])

    def test_model_normalized_answer_cannot_override_numeric_units(self):
        values = parses()
        for item in values:
            item["normalized_answer"] = "30%"
        result = aggregate_parses(values, marginal=True, allowed_pages=[1, 2])
        self.assertEqual(result["answer"], "15%")

    def test_display_answer_cannot_disagree_with_numeric_group(self):
        values = parses()
        values[1]["answer"] = "30%"
        with self.assertRaisesRegex(ValueError, "answer_numeric_metadata_disagree"):
            aggregate_parses(values, marginal=True, allowed_pages=[1, 2])

    def test_distinct_large_precise_values_do_not_round_into_same_group(self):
        first = canonical_number("1234567890123456789012345678901", "number")
        second = canonical_number("1234567890123456789012345678902", "number")
        self.assertNotEqual(first, second)


class RunnerContractTests(unittest.TestCase):
    def test_reorder_control_changes_order_without_new_sources(self):
        client = FakeAPI()
        result = run(CASE, client, "i1_reorder", None)
        self.assertTrue(result["valid"])
        self.assertEqual(len(client.calls), 4)
        self.assertEqual(sum(len(c["pages"]) for c in client.calls), 6)
        self.assertTrue(all(set(c["pages"]) == {1, 2} for c in client.calls[:3]))
        self.assertTrue(any(c["pages"] == [2, 1] for c in client.calls[:3]))

    def test_i1_call_budget_pair_exposures_and_prompts(self):
        clients = [FakeAPI(), FakeAPI()]
        results = [run(CASE, client, arm, None) for client, arm in zip(clients, ("i1_same", "i1_diverse"))]
        for client, result in zip(clients, results):
            self.assertTrue(result["valid"])
            self.assertEqual(len(client.calls), 4)
            self.assertEqual(sum(len(call["pages"]) for call in client.calls), 6)
            self.assertEqual(client.calls[-1]["pages"], [])
            self.assertEqual(len({call["stage"] for call in client.calls[:3]}), 3)
        self.assertEqual([c["prompt"] for c in clients[0].calls[:3]], [c["prompt"] for c in clients[1].calls[:3]])
        self.assertNotEqual([c["pages"] for c in clients[0].calls], [c["pages"] for c in clients[1].calls])

    def test_i2_shared_preparation_and_real_different_image_selection(self):
        first, second = FakeAPI(), FakeAPI()
        run(CASE, first, "i2_relevance", None)
        run(CASE, second, "i2_discriminate", None)
        self.assertEqual(first.calls[0], second.calls[0])
        self.assertEqual(len(first.calls), 2)
        self.assertEqual(len(second.calls), 2)
        self.assertEqual(first.calls[1]["prompt"], second.calls[1]["prompt"])
        self.assertEqual(first.calls[1]["pages"], [1])
        self.assertEqual(second.calls[1]["pages"], [3])

    def test_i4_shared_extraction_no_hidden_extra_call(self):
        first, second = FakeAPI(), FakeAPI()
        early = run(CASE, first, "i4_early", None)
        marginal = run(CASE, second, "i4_marginal", None)
        self.assertEqual(first.calls, second.calls)
        self.assertEqual(len(first.calls), 1)
        self.assertEqual(early["answer"], "30%")
        self.assertEqual(marginal["answer"], "15%")

    def test_empty_pool_failure_without_any_call(self):
        api = FakeAPI()
        for arm in ("i1_same", "i2_discriminate", "i4_early"):
            result = run(dict(CASE, candidate_pages=[]), api, arm, None)
            self.assertFalse(result["valid"])
            self.assertEqual(result["answer"], "")
        self.assertEqual(api.calls, [])


if __name__ == "__main__":
    unittest.main()
