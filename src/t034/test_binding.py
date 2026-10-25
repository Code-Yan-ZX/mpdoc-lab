"""CPU mechanism tests; fixtures are not benchmark improvement estimates."""
from __future__ import annotations

import copy
import json
import unittest

from .binding import parse_extraction, select_evidence, validate_extraction


def fixture():
    requirements = [
        {"id": "entity", "type": "entity", "value": "Mask R-CNN"},
        {"id": "config", "type": "config", "value": "ResNet-50"},
        {"id": "metric", "type": "metric", "value": "AP50"},
    ]
    source = {"page": 2, "object_id": "table_3", "row_path": ["Mask R-CNN", "ResNet-50"],
              "column_path": ["Detection", "AP50"], "bbox": [10, 20, 30, 40]}
    candidate = {"id": "correct", "value": "59.1", "unit": "%", "source": source,
                 "fields": {"entity": "Mask R-CNN", "config": "ResNet-50", "metric": "AP50"},
                 "matches": [{"operand_id": "o1", "requirement_id": r["id"],
                              "status": "true", "quote": r["value"]} for r in requirements]}
    return {"operands": [{"id": "o1", "requirements": requirements}], "candidates": [candidate]}


class BindingMechanismTest(unittest.TestCase):
    def test_supported_control_preserved_and_input_not_mutated(self):
        obj = fixture()
        before = copy.deepcopy(obj)
        results = [select_evidence(obj, arm) for arm in ("U", "I", "J")]
        self.assertEqual(obj, before)
        self.assertEqual([r["selected_ids"] for r in results], [["correct"]] * 3)
        self.assertEqual(len({r["candidate_pool_sha256"] for r in results}), 1)
        self.assertTrue(all(r["candidates"] == obj["candidates"] for r in results))
        self.assertFalse(results[-1]["trained_matcher"])

    def test_cross_row_chimera_is_rejected_but_independent_scores_it(self):
        obj = fixture()
        bad = copy.deepcopy(obj["candidates"][0])
        bad["id"], bad["value"] = "wrong_row", "61.0"
        bad["source"]["row_path"] = ["Mask R-CNN", "ResNet-101"]
        bad["field_sources"] = {"config": obj["candidates"][0]["source"]}
        obj["candidates"].insert(0, bad)
        self.assertEqual(select_evidence(obj, "I")["selected_ids"], ["wrong_row"])
        joint = select_evidence(obj, "J")
        self.assertEqual(joint["selected_ids"], ["correct"])
        cert = joint["operands"][0]["certificate"][0]
        self.assertEqual(cert["joint_state"], "rejected")
        self.assertIn("field:config:different_row_path", cert["hard_rejections"])
        self.assertEqual(joint["candidates"][0]["value"], "61.0")

    def test_wrong_column_and_wrong_table_cannot_supply_fields(self):
        for key, value, reason in [("column_path", ["Detection", "AP75"], "different_column_path"),
                                    ("object_id", "table_4", "different_object_id"),
                                    ("page", 3, "different_page")]:
            with self.subTest(key=key):
                obj = fixture()
                source = copy.deepcopy(obj["candidates"][0]["source"])
                source[key] = value
                obj["candidates"][0]["matches"][2]["source"] = source
                cert = select_evidence(obj)["operands"][0]["certificate"][0]
                self.assertIn(f"match:metric:{reason}", cert["hard_rejections"])
                self.assertEqual(cert["joint_state"], "rejected")

    def test_header_can_omit_irrelevant_axis_and_use_short_hierarchy(self):
        obj = fixture()
        obj["candidates"][0]["field_sources"] = {
            "metric": {"page": 2, "object_id": "table_3", "column_path": ["AP50"]},
            "config": {"page": 2, "object_id": "table_3", "row_path": ["ResNet-50"]},
        }
        self.assertEqual(select_evidence(obj)["selected_ids"], ["correct"])

    def test_explicit_false_veto_keeps_unknown_correct_candidate_for_reread(self):
        obj = fixture()
        wrong = copy.deepcopy(obj["candidates"][0])
        wrong["id"], wrong["value"] = "ap_not_ap50", "37.0"
        wrong["source"]["column_path"] = ["Detection", "AP"]
        wrong["fields"]["metric"] = "AP"
        wrong["matches"][2].update(status="false", quote="AP")
        # Correct fact is only partially resolved by the common reader. The
        # joint selector must retain it; selection itself does not assert 59.1.
        for match in obj["candidates"][0]["matches"][1:]:
            match.update(status="unknown", quote="")
        obj["candidates"].insert(0, wrong)
        independent = select_evidence(obj, "I")
        joint = select_evidence(obj, "J")
        self.assertEqual(independent["selected_ids"], ["ap_not_ap50"])
        self.assertEqual(joint["selected_ids"], [])
        self.assertEqual(joint["fallback_ids"], ["correct"])
        self.assertEqual(joint["answerability"], "not_determined")
        self.assertEqual(len(joint["candidates"]), 2)

    def test_total_and_strongly_are_separate_scope_conditions(self):
        obj = fixture()
        obj["operands"][0]["requirements"] = [{"id": "scope", "type": "scope", "value": "total disapprove"}]
        obj["candidates"][0]["matches"] = [{"operand_id": "o1", "requirement_id": "scope",
                                             "status": "false", "quote": "strongly disapprove"}]
        joint = select_evidence(obj)
        self.assertEqual(joint["selected_ids"], [])
        self.assertEqual(joint["fallback_ids"], [])
        self.assertEqual(joint["answerability"], "not_determined")

    def test_missing_quote_and_source_are_unknown_not_rejection(self):
        for transform, reason in [
            (lambda c: c["matches"][0].update(quote=""), "incomplete_condition_support"),
            (lambda c: c.update(source={}), "unlocated_source"),
            (lambda c: c.update(matches=[]), "incomplete_condition_support"),
        ]:
            with self.subTest(reason=reason):
                obj = fixture()
                transform(obj["candidates"][0])
                joint = select_evidence(obj)
                cert = joint["operands"][0]["certificate"][0]
                self.assertEqual(cert["joint_state"], "unknown")
                self.assertIn(reason, cert["unknown_reasons"])
                self.assertEqual(joint["fallback_ids"], ["correct"])
                self.assertEqual(joint["candidates"], obj["candidates"])

    def test_multiple_operands_have_separate_assignments(self):
        obj = fixture()
        other = copy.deepcopy(obj["operands"][0])
        other["id"] = "o2"
        other["requirements"][2]["value"] = "AP75"
        obj["operands"].append(other)
        second = copy.deepcopy(obj["candidates"][0])
        second["id"], second["value"] = "ap75", "40.2"
        second["source"]["column_path"] = ["Detection", "AP75"]
        for match in second["matches"]:
            match["operand_id"] = "o2"
        obj["candidates"].append(second)
        joint = select_evidence(obj)
        self.assertEqual([x["selected_ids"] for x in joint["operands"]], [["correct"], ["ap75"]])
        self.assertEqual(joint["selected_ids"], ["correct", "ap75"])

    def test_duplicate_candidate_ids_are_ambiguous_even_if_content_identical(self):
        obj = fixture()
        obj["candidates"].append(copy.deepcopy(obj["candidates"][0]))
        joint = select_evidence(obj)
        self.assertEqual(joint["selected_ids"], [])
        for cert in joint["operands"][0]["certificate"]:
            self.assertIn("duplicate_candidate_id", cert["hard_rejections"])
        self.assertEqual(len(joint["candidates"]), 2)

    def test_duplicate_fact_with_new_id_does_not_add_support(self):
        obj = fixture()
        duplicate = copy.deepcopy(obj["candidates"][0])
        duplicate["id"] = "copy"
        obj["candidates"].append(duplicate)
        joint = select_evidence(obj)
        self.assertEqual(joint["selected_ids"], ["correct"])
        self.assertEqual(joint["candidate_aliases"], {"copy": "correct"})
        self.assertIn("duplicate_candidate_fact", joint["operands"][0]["certificate"][1]["hard_rejections"])

    def test_same_cell_conflicting_values_are_quarantined(self):
        obj = fixture()
        bad = copy.deepcopy(obj["candidates"][0])
        bad.update(id="conflict", value="999")
        obj["candidates"].append(bad)
        joint = select_evidence(obj)
        self.assertEqual(joint["selected_ids"], [])
        self.assertTrue(all("conflicting_values_at_source" in c["hard_rejections"]
                            for c in joint["operands"][0]["certificate"]))

    def test_duplicate_match_cannot_overwrite_explicit_negative(self):
        obj = fixture()
        other = copy.deepcopy(obj["candidates"][0]["matches"][2])
        other.update(status="false", quote="AP75")
        obj["candidates"][0]["matches"].append(other)
        cert = select_evidence(obj)["operands"][0]["certificate"][0]
        self.assertEqual(cert["checks"][2]["status"], "false")
        self.assertEqual(cert["joint_state"], "rejected")

    def test_empty_pool_does_not_become_document_unanswerable(self):
        obj = fixture()
        obj["candidates"] = []
        for arm in ("U", "I", "J"):
            selection = select_evidence(obj, arm)
            self.assertEqual(selection["selected_ids"], [])
            self.assertEqual(selection["operands"][0]["state"], "unknown")
            self.assertEqual(selection["answerability"], "not_determined")


class ExtractionContractTest(unittest.TestCase):
    def test_noncanonical_requirement_type_names_are_preserved(self):
        for name in ("age_group", "condition", "dataset", "x" * 64):
            with self.subTest(name=name):
                obj = fixture()
                obj["operands"][0]["requirements"][0]["type"] = name
                self.assertIs(validate_extraction(obj), obj)
                self.assertEqual(parse_extraction(json.dumps(obj)), obj)
                self.assertEqual(select_evidence(obj)["selected_ids"], ["correct"])

    def test_requirement_type_must_be_short_nonempty_string(self):
        for value in (None, 1, True, [], {}, "", "  ", "x" * 65):
            with self.subTest(value=value):
                obj = fixture()
                obj["operands"][0]["requirements"][0]["type"] = value
                with self.assertRaises(ValueError):
                    validate_extraction(obj)

    def test_json_fence_and_first_object_are_accepted(self):
        obj = fixture()
        raw = json.dumps(obj)
        for text in (raw, '```json\n' + raw + '\n```', 'Reader notes\n' + raw + '\nDone.'):
            self.assertEqual(parse_extraction(text, [2]), obj)

    def test_invalid_or_truncated_json_is_never_repaired(self):
        for text in ('{"operands": [', '```json\n{}', 'no object', '{}{}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_extraction(text)

    def test_wrong_page_and_reference_and_boolean_status_rejected(self):
        for mutate in (
            lambda obj: obj["candidates"][0]["source"].update(page=99),
            lambda obj: obj["candidates"][0]["matches"][0].update(requirement_id="not_a_req"),
            lambda obj: obj["candidates"][0]["matches"][0].update(status=True),
            lambda obj: obj["candidates"][0]["source"].update(bbox=[0, 0, 0, 5]),
        ):
            obj = fixture()
            mutate(obj)
            with self.assertRaises(ValueError):
                validate_extraction(obj, [2])

    def test_limits_and_duplicate_query_ids_are_checked(self):
        obj = fixture()
        obj["candidates"] *= 25
        with self.assertRaises(ValueError):
            validate_extraction(obj)
        obj = fixture()
        obj["operands"].append(copy.deepcopy(obj["operands"][0]))
        with self.assertRaises(ValueError):
            validate_extraction(obj)


if __name__ == "__main__":
    unittest.main()
