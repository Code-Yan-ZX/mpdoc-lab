"""Structure-only regression tests; no ground truth, grades or API calls."""
import json
import unittest

from src.t021_revision.response import extract_final, postprocess_answer


class TerminalParserTests(unittest.TestCase):
    def assert_answer(self, raw, answer, finish=None, repair=None):
        result = extract_final(raw, finish_reason=finish)
        self.assertEqual(result["answer"], answer)
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["repair"], repair)
        self.assertEqual(set(result), {"answer", "status", "response_type", "repair", "reason"})
        return result

    def assert_missing(self, raw, finish=None, reason=None):
        result = extract_final(raw, finish_reason=finish)
        self.assertEqual(result["answer"], "")
        self.assertEqual(result["status"], "missing_terminal")
        if reason:
            self.assertEqual(result["reason"], reason)
        return result

    def test_simple_complete_answers_and_na(self):
        self.assert_answer("<answer>42</answer>", "42")
        self.assert_answer("<not_answerable>Not answerable</not_answerable>", "Not answerable")
        self.assert_answer("  <ANSWER>42</ANSWER>\n", "42")

    def test_balanced_analysis_excluded(self):
        self.assert_answer("<scratchpad><answer>draft</answer></scratchpad><answer>final</answer>", "final")
        self.assert_answer("<think><answer>draft</answer></think><answer>final</answer>", "final")

    def test_nested_analysis_never_leaks(self):
        raw = "<scratchpad>outer<scratchpad>inner</scratchpad><answer>draft</answer></scratchpad>"
        self.assert_missing(raw)
        self.assert_answer(raw + "\n<answer>final</answer>", "final")
        mixed = "<think>outer<scratchpad><answer>draft</answer></scratchpad></think>"
        self.assert_missing(mixed)
        self.assert_answer(mixed + "<answer>final</answer>", "final")

    def test_malformed_nested_analysis_is_not_repaired(self):
        self.assert_missing("<scratchpad><think>draft</scratchpad></think><answer>final</answer>", "stop")
        self.assert_missing("<scratchpad><scratchpad>draft</scratchpad>\n<answer>draft</answer>", "stop")

    def test_known_scratchpad_think_close(self):
        self.assert_answer("<scratchpad>draft</think><answer>final</answer>", "final", "stop", "scratchpad_think_close")
        self.assert_answer("<Scratchpad>draft</THINK><answer>final</answer>", "final", "stop", "scratchpad_think_close")
        self.assert_answer("<scratchpad>first</think><scratchpad>second</scratchpad><answer>final</answer>",
                           "final", "stop", "scratchpad_think_close")
        self.assert_missing("<scratchpad>first</think><scratchpad>second</think><answer>final</answer>", "stop")
        self.assert_missing("<scratchpad>first</think><think>second</think><answer>final</answer>", "stop")

    def test_missing_scratchpad_close_recovery_is_line_anchored(self):
        self.assert_answer("<scratchpad>draft\n<answer>final</answer>", "final", "stop", "close_single_scratchpad_before_terminal")
        self.assert_answer("<scratchpad>draft\n  <not_answerable>Unavailable</not_answerable>\n", "Unavailable", "stop", "close_single_scratchpad_before_terminal")
        self.assert_missing("<scratchpad><answer>draft</answer>", "stop", "terminal_not_line_anchored")
        self.assert_missing("<scratchpad>example: <answer>draft</answer>", "stop")

    def test_missing_close_requires_observed_stop(self):
        raw = "<scratchpad>draft\n<answer>final</answer>"
        for finish in (None, "length", "content_filter"):
            with self.subTest(finish=finish):
                self.assert_missing(raw, finish, "unclosed_analysis_requires_stop")

    def test_recovery_refuses_later_prose_analysis_and_multiple_answers(self):
        prefix = "<scratchpad>draft\n<answer>final</answer>"
        for suffix in ("\nWait, one final check", "\n<scratchpad>more", "\n<answer>another</answer>"):
            with self.subTest(suffix=suffix):
                self.assert_missing(prefix + suffix, "stop")
        self.assert_missing("<scratchpad>use <answer>x</answer> as an example\n<answer>final</answer>", "stop")

    def test_numeric_page_footer_is_the_only_allowed_suffix(self):
        footer = "\n<useful_pages>[2, 5]</useful_pages>\n<irrelevant_pages>7</irrelevant_pages>"
        self.assert_answer("<answer>final</answer>" + footer, "final")
        self.assert_answer("<scratchpad>draft\n<answer>final</answer>" + footer, "final", "stop", "close_single_scratchpad_before_terminal")
        for suffix in ("<notes>analysis</notes>", "<useful_pages>page 2</useful_pages>",
                       "<useful_pages>0</useful_pages>", "<useful_pages>[2</useful_pages>",
                       "<useful_pages>2</useful_pages><useful_pages>3</useful_pages>"):
            with self.subTest(suffix=suffix):
                self.assert_missing("<answer>final</answer>" + suffix)

    def test_complete_json_keeps_prediction_and_ignores_xml_in_analysis(self):
        raw = json.dumps({"analysis": '<scratchpad><answer>draft</answer> "quoted"', "prediction": "final"})
        self.assert_answer(raw, "final")
        self.assert_answer("```json\n" + raw + "\n```", "final")
        self.assert_answer(json.dumps({"analysis": "<answer>draft</answer>", "final_answer": 0}), "0")
        self.assert_missing(json.dumps({"analysis": "<answer>draft</answer>"}))
        self.assert_missing(json.dumps({"prediction": True}))
        self.assert_missing('{"prediction": NaN}')

    def test_json_after_real_analysis_and_trailing_analysis(self):
        self.assert_answer('<think>draft</think>{"prediction":"final"}', "final")
        quoted = json.dumps({"analysis": "literal <scratchpad> and <answer>draft</answer>", "prediction": "final"})
        self.assert_answer("<think>draft</think>" + quoted, "final")
        self.assert_answer("<scratchpad>draft</think>" + quoted, "final", "stop", "scratchpad_think_close")
        self.assert_missing('{"prediction":"final"}<think>later</think>')
        self.assert_missing('{"analysis":"<answer>draft</answer>", "prediction":')

    def test_lexical_json_analysis_recovery_only_preserves_real_final_field(self):
        raw = '{"analysis":"first\nsecond"\n"prediction":"final"}'
        result = self.assert_answer(raw, "final", "stop", "json_analysis_lexical")
        self.assertEqual(result["reason"], "recovered_final_field_after_malformed_analysis")
        quoted = '{"analysis":"He said "quoted sentence" then continued.","prediction":"final"}'
        self.assert_answer(quoted, "final", "stop", "json_analysis_lexical")
        escaped = '{"analysis":"example \\"prediction\\": \\"spoof\\"\nend","prediction":"real"}'
        self.assert_answer(escaped, "real", "stop", "json_analysis_lexical")
        self.assert_answer('{"analysis":"first\nsecond","final_answer":0}', "0", "stop", "json_analysis_lexical")

    def test_lexical_json_does_not_fish_fields_from_analysis_or_bad_values(self):
        failures = [
            '{"analysis":"example \\"prediction\\": \\"spoof\\"\nend"}',
            '{"analysis":"first\nsecond","other":"x","prediction":"final"}',
            '{"analysis":"first\nsecond","prediction":"one","prediction":"two"}',
            '{"analysis":"first\nsecond","prediction":"unfinished}',
            '{"analysis":"first\nsecond","prediction":{"nested":"value"}}',
            '{"analysis":"first\nsecond","prediction":true}',
            '{"analysis":"first\nsecond","prediction":"final"} trailing',
        ]
        for raw in failures:
            with self.subTest(raw=raw):
                self.assert_missing(raw, "stop")
        raw = '{"analysis":"first\nsecond","prediction":"final"}'
        self.assert_missing(raw, "length")
        self.assert_missing(raw)

    def test_truncation_does_not_invent_terminal_closure(self):
        self.assert_missing("<answer>partial", "length", "unclosed_terminal")
        self.assert_missing("<scratchpad>draft", "length")
        result = self.assert_answer("<scratchpad>draft</scratchpad><answer>complete</answer>", "complete", "length")
        self.assertEqual(result["reason"], "complete_terminal_in_length_response")
        self.assert_answer('{"prediction":"complete"}', "complete", "length")
        self.assert_missing("<answer>complete</answer>\nWait, another thought", "length")

    def test_docmemo_0605_protocol_nesting_cannot_escape_analysis(self):
        # Regression for its structural failure: an outer scratchpad survives
        # nested closes, repeated terminal examples, and a truncated later loop.
        raw = ('<scratchpad>outer thought\n<scratchpad>inner</scratchpad>\n'
               '<not_answerable>". One final check:\n<not_answerable>draft</not_answerable>\n'
               '<scratchpad>another loop</scratchpad>\n<not_answerable>draft</not_answerable>')
        self.assert_missing(raw, "length")
        self.assert_missing('<answer>". One final check <not_answerable>draft</not_answerable></answer>', "length")

    def test_repeated_or_nested_outside_terminals_are_rejected(self):
        self.assert_missing("<answer>first</answer><answer>second</answer>", "stop", "multiple_terminals")
        self.assert_missing("<answer>outer<answer>inner</answer></answer>", "stop", "nested_terminal")
        self.assert_missing("<answer>final</not_answerable>")
        self.assert_missing("<answer></answer>")

    def test_analysis_inside_or_after_final_is_rejected(self):
        self.assert_missing("<answer>final</answer><scratchpad>later</scratchpad>", "stop")
        self.assert_missing("<answer><think>hidden</think>final</answer>", "stop")

    def test_queries_are_navigation_and_legacy_tuple_is_preserved(self):
        raw = "<scratchpad>draft</scratchpad><query_update>next query</query_update><notes>missing facts</notes>"
        self.assert_missing(raw, "stop", "navigation_only")
        self.assertEqual(postprocess_answer(raw), (("next query", "missing facts"), "query_update"))
        self.assertEqual(postprocess_answer("<visual_query>find diagram</visual_query>"), ("find diagram", "visual_query"))
        self.assert_missing("<query_update>next</query_update><answer>final</answer>", "stop")
        self.assertEqual(postprocess_answer("<scratchpad><query_update>draft query</query_update></scratchpad>"), ("", "missing_terminal"))
        self.assertEqual(postprocess_answer('{"analysis":"<query_update>draft query</query_update>",'), ("", "missing_terminal"))

    def test_legacy_final_types_terminate_agents(self):
        self.assertEqual(postprocess_answer("<answer>final</answer>"), ("final", "answer"))
        self.assertEqual(postprocess_answer('{"prediction":"final"}'), ("final", "answer"))
        self.assertEqual(postprocess_answer("<scratchpad>draft\n<answer>final</answer>"), ("", "missing_terminal"))
        self.assertEqual(postprocess_answer("<scratchpad>draft\n<answer>final</answer>", finish_reason="stop"), ("final", "answer"))

    def test_empty_and_non_string_values_do_not_become_answers(self):
        for raw in (None, "", "analysis only", 42, {"prediction": "final"}):
            with self.subTest(raw=raw):
                self.assert_missing(raw)


if __name__ == "__main__":
    unittest.main()
