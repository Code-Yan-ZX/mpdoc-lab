"""Mechanism and schema checks with synthetic inputs; no model or QA grades."""
from __future__ import annotations

import copy
import json
import unittest

from .selector import (ScoreValidationError, SelectorConfig, _numeric_signature, parse_shared_scores,
                       select_pages)


def fixture():
    source = {
        "a": {"unit_id": "a", "page_id": 1, "text": "Revenue rose from twenty to forty million dollars",
              "bbox": [10, 20, 300, 40], "source_valid": True},
        "b": {"unit_id": "b", "page_id": 2, "text": "Operating margin improved in northern factories",
              "bbox": [10, 20, 300, 40], "source_valid": True},
    }
    payload = {"overview": "Financial performance and operating margin.",
               "pages": [{"page_id": 1, "relevance": 0.8}, {"page_id": 2, "relevance": 0.8}],
               "units": [{"unit_id": "a", "r": 0.9, "c": 1.0},
                         {"unit_id": "b", "r": 0.9, "c": 0.0}]}
    return source, payload


def parsed(source, payload, pages=(1, 2)):
    return parse_shared_scores(payload, source_index=source, question_id="synthetic-001",
                               candidate_page_ids=pages)


class OmissionMechanismTest(unittest.TestCase):
    def test_near_identical_long_numeric_facts_both_earn_coverage(self):
        common = ' '.join('context'+chr(97+i//26)+chr(97+i%26) for i in range(94))
        for left, right in (('year 2024 value 80%', 'year 2025 value 80%'),
                            ('year 2024 value 80%', 'year 2024 value 81%'),
                            ('revenue 10 profit 20', 'revenue 20 profit 10'),
                            ('change +10.5%', 'change -10.5%'),
                            ('ratio 10.5%', 'ratio 10.5')):
            source, payload = fixture()
            source['a']['text'] = common+' '+left
            source['b']['text'] = common+' '+right
            for row in payload['units']:
                row.update(r=0.9, c=0.0)
            scores = parsed(source, payload)
            self.assertGreaterEqual(scores.page_similarities[0][2], 0.9)
            for arm in ('C', 'D'):
                with self.subTest(left=left, right=right, arm=arm):
                    result = select_pages(scores, arm, SelectorConfig(page_budget=2))
                    self.assertEqual(len(result.audit['clusters']), 2)
                    self.assertEqual(result.audit['steps'][1]['candidates'][0]['marginal_coverage'], 0.9)
                    self.assertEqual(result.audit['final_covered_cluster_ids'], ['a', 'b'])
                    self.assertEqual(result.audit['deduplication_numeric_guard'],
                                     'identical_ordered_nfkc_numeric_literals_v1')

    def test_exact_numeric_duplicate_does_not_inflate_coverage(self):
        source, payload = fixture()
        source['a']['text'] = 'Revenue in 2024 was +10.5% and profit was 20.25 million.'
        payload['units'][0]['c'] = 0.0
        baseline = parsed(source, payload)
        source['a_copy'] = dict(source['a'], unit_id='a_copy')
        payload['units'].append(dict(unit_id='a_copy', r=0.9, c=0.0))
        duplicate = parsed(source, payload)
        for arm in ('C', 'D'):
            before = select_pages(baseline, arm).audit
            after = select_pages(duplicate, arm).audit
            self.assertEqual(before['coverage_denominator'], after['coverage_denominator'])
            self.assertEqual(before['steps'], after['steps'])
            self.assertEqual(after['clusters'][0]['unit_ids'], ['a', 'a_copy'])
            self.assertEqual(after['clusters'][0]['numeric_literal_signature'], ['2024', '+10.5%', '20.25'])

    def test_numeric_signature_preserves_order_multiplicity_and_literal_forms(self):
        self.assertEqual(_numeric_signature('２０１９ − １０．５ ％ +2e-3'),
                         ('2019', '-10.5%', '+2e-3'))
        self.assertNotEqual(_numeric_signature('Revenue 10 profit 20'),
                            _numeric_signature('Revenue 20 profit 10'))
        self.assertNotEqual(_numeric_signature('10 appears once'),
                            _numeric_signature('10 appears twice 10'))
        self.assertNotEqual(_numeric_signature('value 1,234'), _numeric_signature('value 1.234'))

    def test_reordered_nonnumeric_duplicate_remains_one_clue(self):
        source, payload = fixture()
        source['b']['text'] = ' '.join(reversed(source['a']['text'].split()))
        payload['units'][0]['c'] = 0.0
        for arm in ('C', 'D'):
            result = select_pages(parsed(source, payload), arm)
            self.assertEqual(len(result.audit['clusters']), 1)
            self.assertEqual(result.audit['steps'][1]['candidates'][0]['marginal_coverage'], 0.0)

    def test_removing_summary_clue_increases_only_its_omission_weight(self):
        source, payload = fixture()
        before = parsed(source, payload)
        config = SelectorConfig(page_budget=1)
        self.assertEqual(select_pages(before, "C", config).selected_page_ids, (1,))
        self.assertEqual(select_pages(before, "D", config).selected_page_ids, (2,))
        before_cluster = select_pages(before, "D", config).audit["clusters"][0]
        self.assertEqual(before_cluster["omission_weight"], 0.0)

        # The scorer's c is its query-related retention measurement; this
        # synthetic intervention leaves the source and every other score fixed.
        payload["units"][0]["c"] = 0.0
        after = parsed(source, payload)
        after_cluster = select_pages(after, "D", config).audit["clusters"][0]
        self.assertEqual(after_cluster["omission_weight"], 0.9)
        self.assertEqual(after_cluster["ordinary_weight"], before_cluster["ordinary_weight"])
        self.assertEqual(select_pages(after, "D", config).selected_page_ids, (1,))
        self.assertEqual(before.page_similarities, after.page_similarities)
        self.assertEqual(before.source_index_sha256, after.source_index_sha256)
        self.assertEqual(select_pages(before, "C", config).audit["steps"],
                         select_pages(after, "C", config).audit["steps"])

    def test_missing_source_never_marks_clue_covered_or_omitted(self):
        for validity in (False, None):
            source, payload = fixture()
            source["a"].update(source_valid=validity, bbox=None, text="")
            payload["units"][0]["c"] = 0.0
            for arm in ("C", "D"):
                result = select_pages(parsed(source, payload), arm, SelectorConfig(page_budget=2))
                self.assertNotIn("a", result.audit["final_covered_cluster_ids"])
                self.assertNotIn("a", [c["cluster_id"] for c in result.audit["clusters"]])
                self.assertEqual(result.audit["excluded_units"][0]["reasons"],
                                 ["source_anchor_invalid_or_unknown"])

    def test_unknown_r_or_c_is_jointly_excluded_without_zero_fill(self):
        for field in ("r", "c"):
            source, payload = fixture()
            payload["units"][0][field] = None
            scores = parsed(source, payload)
            for arm in ("C", "D"):
                result = select_pages(scores, arm)
                self.assertEqual(result.audit["coverage_denominator"], 1)
                self.assertNotIn("a", result.audit["final_covered_cluster_ids"])
                self.assertTrue(result.audit["excluded_units"])

    def test_all_unknown_source_scores_cannot_create_coverage(self):
        source, payload = fixture()
        for row in payload["units"]:
            row["r"] = row["c"] = None
        for arm in ("C", "D"):
            result = select_pages(parsed(source, payload), arm)
            self.assertEqual(result.audit["clusters"], [])
            self.assertEqual(result.audit["coverage_denominator"], 1)
            self.assertEqual(result.audit["final_covered_cluster_ids"], [])
            self.assertTrue(all(candidate["marginal_coverage"] == 0
                                for step in result.audit["steps"] for candidate in step["candidates"]))

    def test_copying_near_duplicate_has_no_extra_coverage_reward(self):
        source, payload = fixture()
        source["a"]["text"] = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
        payload["units"][0].update(r=0.9, c=0.0)
        baseline = parsed(source, payload)
        source["a_duplicate"] = dict(source["a"], unit_id="a_duplicate",
                                     text=source["a"]["text"] + " lambda")
        payload["units"].append({"unit_id": "a_duplicate", "r": 0.9, "c": 0.0})
        duplicated = parsed(source, payload)
        for arm in ("C", "D"):
            before = select_pages(baseline, arm, SelectorConfig(page_budget=1)).audit
            after = select_pages(duplicated, arm, SelectorConfig(page_budget=1)).audit
            self.assertEqual(before["coverage_denominator"], after["coverage_denominator"])
            self.assertEqual(before["steps"][0]["candidates"], after["steps"][0]["candidates"])
            self.assertEqual(after["clusters"][0]["unit_ids"], ["a", "a_duplicate"])

    def test_same_clue_on_second_page_cannot_earn_coverage_twice(self):
        source, payload = fixture()
        source["b"]["text"] = source["a"]["text"]
        payload["units"][0]["c"] = 0.0
        scores = parsed(source, payload)
        for arm in ("C", "D"):
            result = select_pages(scores, arm, SelectorConfig(page_budget=2))
            self.assertEqual(result.audit["coverage_denominator"], 1)
            first = result.audit["steps"][0]["candidates"][0]
            second = result.audit["steps"][1]["candidates"][0]
            self.assertEqual(first["marginal_coverage"], 0.9)
            self.assertEqual(second["marginal_coverage"], 0.0)
            self.assertEqual(second["new_cluster_ids"], [])

    def test_c_and_d_are_identical_when_every_c_is_zero(self):
        source, payload = fixture()
        for unit in payload["units"]:
            unit["c"] = 0.0
        scores = parsed(source, payload)
        for budget in (0, 1, 2, 8):
            config = SelectorConfig(page_budget=budget)
            c = select_pages(scores, "C", config)
            d = select_pages(scores, "D", config)
            self.assertEqual(c.selected_page_ids, d.selected_page_ids)
            self.assertEqual(c.audit["steps"], d.audit["steps"])
            self.assertEqual(c.audit["coverage_denominator"], d.audit["coverage_denominator"])

    def test_mmr_uses_source_redundancy_and_b_stays_independent(self):
        source, payload = fixture()
        source["b"]["text"] = source["a"]["text"]
        source["c"] = dict(source["a"], unit_id="c", page_id=3,
                           text="Unrelated technical appendix weather ecology")
        payload["pages"] = [{"page_id": 1, "relevance": 1.0},
                            {"page_id": 2, "relevance": 0.99},
                            {"page_id": 3, "relevance": 0.8}]
        payload["units"].append({"unit_id": "c", "r": 0.1, "c": 0.0})
        scores = parsed(source, payload, (1, 2, 3))
        config = SelectorConfig(page_budget=2, coverage_weight=0.0)
        self.assertEqual(select_pages(scores, "B", config).selected_page_ids, (1, 2))
        self.assertEqual(select_pages(scores, "C", config).selected_page_ids, (1, 3))
        self.assertEqual(select_pages(scores, "D", config).selected_page_ids, (1, 3))

    def test_ordinary_coverage_can_reorder_equal_mmr_base(self):
        source, payload = fixture()
        payload["units"][0]["r"] = 0.1
        scores = parsed(source, payload)
        self.assertEqual(select_pages(scores, "B", SelectorConfig(page_budget=1)).selected_page_ids, (1,))
        self.assertEqual(select_pages(scores, "C", SelectorConfig(page_budget=1)).selected_page_ids, (2,))


class BudgetAndAuditTest(unittest.TestCase):
    def test_budget_is_hard_cap_with_deterministic_ties_and_reader_order(self):
        source, payload = fixture()
        for row in payload["units"]:
            row["c"] = 0.0
        scores = parsed(source, payload)
        for arm in ("B", "C", "D"):
            self.assertEqual(select_pages(scores, arm, SelectorConfig(page_budget=0)).selected_page_ids, ())
            self.assertEqual(select_pages(scores, arm, SelectorConfig(page_budget=1)).selected_page_ids, (1,))
            result = select_pages(scores, arm, SelectorConfig(page_budget=8))
            self.assertEqual(result.selected_page_ids, (1, 2))
            self.assertEqual(result.audit["reader_page_order"], [1, 2])
            self.assertEqual(result.audit["tie_break"], "ascending_page_id")
            self.assertEqual(result.to_dict()["selected_page_ids"], [1, 2])
            json.dumps(result.to_dict(), allow_nan=False)

    def test_canonical_order_and_hash_ignore_payload_order(self):
        source, payload = fixture()
        before = parsed(source, payload)
        source = dict(reversed(list(source.items())))
        payload["pages"].reverse()
        payload["units"].reverse()
        after = parsed(source, payload, (2, 1))
        self.assertEqual(before, after)
        self.assertEqual(select_pages(before, "D").to_dict(), select_pages(after, "D").to_dict())

    def test_unknown_page_relevance_cannot_be_filled_with_zero(self):
        source, payload = fixture()
        payload["pages"][0]["relevance"] = None
        for arm in ("B", "C", "D"):
            result = select_pages(parsed(source, payload), arm)
            self.assertEqual(result.selected_page_ids, (2,))
            self.assertEqual(result.audit["excluded_page_ids"], [1])

    def test_invalid_configuration_is_rejected(self):
        for kwargs in ({"page_budget": -1}, {"page_budget": True}, {"page_budget": 2.5},
                       {"mmr_relevance_weight": float("nan")}, {"coverage_weight": 1.1},
                       {"duplicate_threshold": 0.0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                SelectorConfig(**kwargs)


class StrictSchemaTest(unittest.TestCase):
    def test_strict_complete_output_rejects_extra_missing_and_repeated_ids(self):
        source, payload = fixture()
        variations = []
        extra = copy.deepcopy(payload); extra["answer"] = "private answer"; variations.append(extra)
        extra = copy.deepcopy(payload); extra["units"][0]["bbox"] = [0, 0, 10, 10]; variations.append(extra)
        missing = copy.deepcopy(payload); missing["units"].pop(); variations.append(missing)
        missing = copy.deepcopy(payload); missing["pages"].pop(); variations.append(missing)
        missing = copy.deepcopy(payload); del missing["units"][0]["c"]; variations.append(missing)
        repeated = copy.deepcopy(payload); repeated["units"].append(repeated["units"][0]); variations.append(repeated)
        repeated = copy.deepcopy(payload); repeated["pages"].append(repeated["pages"][0]); variations.append(repeated)
        unknown = copy.deepcopy(payload); unknown["units"][0]["unit_id"] = "unanchored"; variations.append(unknown)
        unknown = copy.deepcopy(payload); unknown["pages"][0]["page_id"] = 9; variations.append(unknown)
        for variant in variations:
            with self.subTest(variant=variant), self.assertRaises(ScoreValidationError):
                parsed(source, variant)

    def test_bad_ranges_and_missing_are_not_normalized_or_coerced(self):
        source, payload = fixture()
        for field in ("r", "c"):
            for invalid in (-0.01, 1.01, "0.8", True, float("nan"), float("inf"), [], {}):
                changed = copy.deepcopy(payload)
                changed["units"][0][field] = invalid
                with self.subTest(field=field, value=invalid), self.assertRaises(ScoreValidationError):
                    parsed(source, changed)
        for invalid in (False, -0.01, "1", float("inf")):
            changed = copy.deepcopy(payload)
            changed["pages"][0]["relevance"] = invalid
            with self.assertRaises(ScoreValidationError):
                parsed(source, changed)

    def test_raw_json_rejects_duplicates_nonfinite_and_markdown(self):
        source, payload = fixture()
        raw = json.dumps(payload)
        self.assertEqual(parsed(source, raw), parsed(source, payload))
        variants = [raw.replace('"overview":', '"overview":"bad","overview":', 1),
                    raw.replace('0.8', 'NaN', 1), "```json\n" + raw + "\n```"]
        for changed in variants:
            with self.assertRaises(ScoreValidationError):
                parsed(source, changed)

    def test_source_validity_requires_real_anchor_and_matching_identity(self):
        source, payload = fixture()
        for update in ({"bbox": None}, {"bbox": [10, 20, 10, 40]},
                       {"bbox": [0, 0, float("inf"), 40]}, {"bbox": [-1, 0, 10, 40]},
                       {"text": ""}, {"source_valid": 1}, {"page_id": 9},
                       {"unit_id": "different"}):
            changed = copy.deepcopy(source)
            changed["a"].update(update)
            with self.subTest(update=update), self.assertRaises(ScoreValidationError):
                parsed(changed, payload)


if __name__ == "__main__":
    unittest.main()
