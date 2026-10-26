"""CPU-only checks for evidence loss and page identity at the T042 boundary."""

import json
import unittest

from src.t042.mechanism import PAGE_INSTRUCTIONS, parse_page


def response(page=7, relevance="IR", clues=None):
    return json.dumps({"page": page, "relevance": relevance, "clues": clues or []})


class PageMechanismTests(unittest.TestCase):
    def test_b_preserves_every_raw_character_and_image(self):
        raw = "  Partial fact: A, 2024, 37 percent.\nUncertain label.\n"
        parsed = parse_page("B", raw, 7, "stop")
        self.assertTrue(parsed["keep_image"])
        self.assertTrue(parsed["notes"].endswith(raw))
        self.assertEqual(parsed["parse_status"], "plain_text")

    def test_only_explicit_ir_filters_image(self):
        for label, keep in (("CR", True), ("R", True), ("IR", False)):
            with self.subTest(label=label):
                parsed = parse_page("C", response(relevance=label), 7, "stop")
                self.assertEqual(parsed["keep_image"], keep)
                self.assertEqual(parsed["relevance"], label)

    def test_ir_image_removal_does_not_remove_any_clue_or_field(self):
        clues = [
            {"content": "A 2024 = 37%", "region": "paragraph 1", "insight": "", "rationale": "partial evidence"},
            {"content": "B 2023 = 19万元", "region": "paragraph 2", "insight": "different year", "rationale": "scope warning"},
        ]
        parsed = parse_page("C", response(clues=clues), 7, "stop")
        self.assertFalse(parsed["keep_image"])
        self.assertEqual(json.loads(parsed["notes"].split("\n", 1)[1]), clues)

    def test_truncation_never_filters_even_if_json_looks_complete(self):
        raw = response()
        parsed = parse_page("C", raw, 7, "length")
        self.assertTrue(parsed["keep_image"])
        self.assertEqual(parsed["parse_status"], "length_fallback")
        self.assertTrue(parsed["notes"].endswith(raw))

    def test_unknown_completion_never_filters(self):
        for reason in (None, "", "content_filter", "tool_calls"):
            with self.subTest(reason=reason):
                self.assertTrue(parse_page("C", response(), 7, reason)["keep_image"])

    def test_wrong_or_coerced_page_ids_never_filter(self):
        for page in (8, "7", 7.0, True, None):
            with self.subTest(page=page):
                parsed = parse_page("C", response(page=page), 7, "stop")
                self.assertTrue(parsed["keep_image"])
                self.assertEqual(parsed["parse_status"], "page_mismatch_fallback")

    def test_invalid_json_preserves_raw_and_image(self):
        for raw in ("", 'Has_Chart: No\nRelevance: Irrelevant', '{"page": 7,', 'text ' + response(), response() + " trailing"):
            with self.subTest(raw=raw):
                parsed = parse_page("C", raw, 7, "stop")
                self.assertTrue(parsed["keep_image"])
                self.assertTrue(parsed["notes"].endswith(raw))

    def test_duplicate_keys_cannot_overwrite_relevance_to_ir(self):
        raw = '{"page":7,"relevance":"R","relevance":"IR","clues":[]}'
        parsed = parse_page("C", raw, 7, "stop")
        self.assertTrue(parsed["keep_image"])
        self.assertEqual(parsed["parse_status"], "invalid_json_fallback")

    def test_incomplete_or_unknown_schema_cannot_filter(self):
        values = [
            {"page": 7, "relevance": "IR"},
            {"page": 7, "relevance": "unknown", "clues": []},
            {"page": 7, "relevance": "IR", "clues": {}, "extra": "fact"},
            {"page": 7, "relevance": "IR", "clues": [{"content": "37"}]},
            {"page": 7, "relevance": "IR", "clues": [{"content": 37, "region": "p1", "insight": "", "rationale": ""}]},
            {"page": 7, "relevance": "IR", "clues": [{"content": "37", "region": "", "insight": "", "rationale": ""}]},
        ]
        for value in values:
            with self.subTest(value=value):
                self.assertTrue(parse_page("C", json.dumps(value), 7, "stop")["keep_image"])

    def test_single_complete_fence_is_accepted_without_prose(self):
        parsed = parse_page("C", "```json\n" + response() + "\n```", 7, "stop")
        self.assertFalse(parsed["keep_image"])

    def test_b_and_c_have_identical_note_headers(self):
        b = parse_page("B", "notes", 7, "stop")
        c = parse_page("C", response(), 7, "stop")
        self.assertEqual(b["notes"].split("\n", 1)[0], c["notes"].split("\n", 1)[0])

    def test_instruction_contract_is_role_local_and_clean(self):
        for instruction in PAGE_INSTRUCTIONS.values():
            self.assertIn("Do not give a final answer", instruction)
            self.assertNotIn("build logs", instruction)
            self.assertNotIn("{question}", instruction)
        self.assertIn("All clues will be passed", PAGE_INSTRUCTIONS["C"])


if __name__ == "__main__":
    unittest.main()
