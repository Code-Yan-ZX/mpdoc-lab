"""CPU tests of reporting invariants; no generation or evaluator requests."""
from copy import deepcopy
import csv
import json
from pathlib import Path
import tempfile
import unittest

from src.t045.analysis import (
    COMPLETED_METHOD_VIEW_ARMS, analyze_data, attach_runtime_reporting, attach_source_intervention_reporting,
    describe_source_cards, docpilot_termination, exact_mcnemar, generation_fingerprint,
    load_source_card_descriptors, paired_comparisons, write_report,
)
from src.t045.common import digest, sha


def fixture(arm_scores, *, split="formal", pdfs=None):
    n = len(next(iter(arm_scores.values())))
    cases = [dict(sample_id=f"s{i}", split=split, group="single",
                  pdf_sha256=(pdfs or [format(j + 1, "064x") for j in range(n)])[i],
                  input=dict(doc_id=f"alias-{i}.pdf", question=f"Question {i}?", answer="yes"))
             for i in range(n)]
    results, judgments = {}, []
    for arm, scores in arm_scores.items():
        results[arm] = []
        for case, score in zip(cases, scores, strict=True):
            row = dict(sample_id=case["sample_id"], arm=arm, split=split,
                       pdf_sha256=case["pdf_sha256"], input_sha256=digest(case["input"]),
                       plan_sha256="plan", predicted_answer="yes" if score else "no",
                       execution_status="success", final_finish_reason="stop",
                       calls=2, prompt_tokens=100, completion_tokens=10, unknown_usage_calls=0,
                       image_exposures=3, length_choices=0, elapsed_seconds=1,
                       model_http_seconds=.8, pages_for_qa=[1, 2, 3])
            results[arm].append(row)
            judgments.append(dict(sample_id=case["sample_id"], arm=arm, split=split,
                                  pdf_sha256=case["pdf_sha256"], plan_sha256="plan",
                                  predicted_answer=row["predicted_answer"],
                                  generation_fingerprint=generation_fingerprint(row, case),
                                  unresolved_judge=False, score=score, judge_model="gpt-6-luna",
                                  judge_max_tokens=512, judge_temperature=0,
                                  add_notanswerable=True, execution_failure=False))
    return dict(arms=list(arm_scores)), cases, results, judgments


def analyze(fixture_data, **kwargs):
    plan, cases, results, judgments = fixture_data
    split = cases[0]["split"]
    return analyze_data(plan, cases, results, judgments, plan_sha256="plan",
                        splits=(split,), expected_counts={split: len(cases)}, **kwargs)


def rebind(data, arm, index):
    _, cases, results, judgments = data
    row = results[arm][index]
    grade = next(j for j in judgments if j["sample_id"] == row["sample_id"] and j["arm"] == arm)
    grade["generation_fingerprint"] = generation_fingerprint(row, cases[index])
    grade["predicted_answer"] = row["predicted_answer"]
    grade["execution_failure"] = row["execution_status"] != "success"


class CompletenessTests(unittest.TestCase):
    def test_one_missing_result_withholds_every_effect_and_replaces_stale_tables(self):
        data = fixture({"A_sd": [1, 0], "B_doclens": [1, 1]})
        complete = analyze(data)
        self.assertEqual(complete["effects"]["formal"]["arms"]["A_sd"]["n"], 2)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            write_report(target, complete)
            with (target / "paired.csv").open() as file:
                self.assertEqual(len(list(csv.DictReader(file))), 1)
            data[2]["B_doclens"].pop()
            incomplete = analyze(data)
            self.assertEqual(incomplete["status"], "progress_only")
            self.assertNotIn("effects", incomplete)
            self.assertEqual(incomplete["progress"]["formal"]["B_doclens"]["expected_samples"], 2)
            self.assertEqual(incomplete["progress"]["formal"]["B_doclens"]["missing_generation_ids"], ["s1"])
            self.assertNotIn("observed_accuracy_leaders", incomplete["decision"])
            write_report(target, incomplete)
            with (target / "paired.csv").open() as file:
                self.assertEqual(list(csv.DictReader(file)), [])
            self.assertNotIn("effects", json.loads((target / "summary.json").read_text()))

    def test_missing_unresolved_stale_and_duplicate_labels_all_block(self):
        for failure in ("missing", "unresolved", "stale", "duplicate"):
            with self.subTest(failure=failure):
                data = fixture({"A_sd": [1, 0], "B_doclens": [1, 1]})
                grades = data[3]
                if failure == "missing":
                    grades.pop()
                elif failure == "unresolved":
                    grades[-1].update(unresolved_judge=True, score=None)
                elif failure == "stale":
                    grades[-1]["generation_fingerprint"] = "stale"
                else:
                    grades.append(deepcopy(grades[-1]))
                report = analyze(data)
                self.assertNotEqual(report["status"], "complete")
                self.assertNotIn("effects", report)

    def test_formal_exclusion_is_explicit_never_inferred_from_missing_results(self):
        data = fixture({"A_sd": [1, 0], "D_docpilot": [0, 0]})
        data[2]["D_docpilot"] = []
        data[3][:] = [r for r in data[3] if r["arm"] != "D_docpilot"]
        self.assertEqual(analyze(data)["status"], "progress_only")
        report = analyze(data, eligibility={"formal_arms": ["A_sd"], "reason": "interface unavailable"})
        self.assertEqual(report["status"], "complete")
        self.assertEqual(list(report["effects"]["formal"]["arms"]), ["A_sd"])
        self.assertFalse(report["progress"]["formal"]["D_docpilot"]["included_in_effects"])
        self.assertEqual(report["excluded_formal_arms"], ["D_docpilot"])

    def test_interface_can_be_reported_without_formal_generations(self):
        data = fixture({"A_sd": [1, 0], "B_doclens": [0, 1]}, split="interface")
        report = analyze(data)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["decision"]["status"], "interface_only_no_method_selection")
        self.assertNotIn("formal", report["effects"])

    def test_fixed_denominator_does_not_shrink_to_observed_cohort(self):
        plan, cases, results, grades = fixture({"A_sd": [1, 0]})
        report = analyze_data(plan, cases, results, grades, plan_sha256="plan", splits=("formal",))
        self.assertEqual(report["status"], "invalid_progress_only")
        self.assertNotIn("effects", report)
        self.assertIn("formal case denominator 2 != expected 160", report["validation_errors"])

    def test_execution_failure_stays_in_denominator_and_cannot_score_correct(self):
        data = fixture({"A_sd": [1, 0]})
        row = data[2]["A_sd"][1]
        row.update(execution_status="failed", predicted_answer="")
        rebind(data, "A_sd", 1)
        report = analyze(data)
        arm = report["effects"]["formal"]["arms"]["A_sd"]
        self.assertEqual((arm["n"], arm["correct"], arm["execution_failures"]), (2, 1, 1))
        data[3][1]["score"] = 1
        self.assertEqual(analyze(data)["status"], "invalid_progress_only")

    def test_unknown_usage_is_not_reported_as_complete_cost(self):
        data = fixture({"A_sd": [1, 0]})
        data[2]["A_sd"][1].update(unknown_usage_calls=1, prompt_tokens=0)
        rebind(data, "A_sd", 1)
        arm = analyze(data)["effects"]["formal"]["arms"]["A_sd"]
        self.assertIsNone(arm["prompt_tokens"])
        self.assertIsNone(arm["prompt_tokens_per_expected_sample"])
        self.assertEqual(arm["prompt_tokens_recorded_subtotal"], 100)
        self.assertEqual(arm["unknown_usage_calls"], 1)
        self.assertEqual(arm["image_exposures"], 6)


class PairingTests(unittest.TestCase):
    def test_pair_direction_and_exact_discordance_test(self):
        data = fixture({"A_sd": [1, 0, 0, 1], "B_doclens": [0, 1, 1, 1]})
        pair = analyze(data)["effects"]["formal"]["paired"][0]
        self.assertEqual(pair["direction"], "B_doclens - A_sd")
        self.assertEqual((pair["b_wins"], pair["b_losses"], pair["net_correct"]), (2, 1, 1))
        self.assertEqual(pair["net_percentage_points"], 25)
        self.assertEqual((pair["both_correct"], pair["both_incorrect"]), (1, 0))
        # With six wins and no losses, the exact two-sided binomial probability
        # is the two all-identical outcomes among the 64 equiprobable outcomes.
        self.assertEqual(exact_mcnemar(6, 0), (2 / 64, 1 / 64))
        self.assertEqual(exact_mcnemar(0, 6), (2 / 64, 1.0))
        self.assertEqual(exact_mcnemar(0, 0), (1.0, 1.0))

    def test_identical_physical_pdf_aliases_are_one_cluster(self):
        shared_pdf = "a" * 64
        data = fixture({"A_sd": [0, 0, 1], "B_doclens": [1, 1, 0]}, pdfs=[shared_pdf] * 3)
        pair = analyze(data)["effects"]["formal"]["paired"][0]
        self.assertEqual(pair["pdf_clusters"], 1)
        # Every resample must contain all three questions in this one PDF,
        # despite three different doc_id aliases and discordant outcomes.
        self.assertAlmostEqual(pair["cluster_bootstrap_ci95_low_pp"], 100 / 3)
        self.assertAlmostEqual(pair["cluster_bootstrap_ci95_high_pp"], 100 / 3)

    def test_pdf_clusters_preserve_question_weighting_and_reverse_symmetry(self):
        pdfs = ["a" * 64] * 9 + ["b" * 64]
        data = fixture({"A_sd": [0] * 9 + [1], "B_doclens": [1] * 9 + [0]}, pdfs=pdfs)
        cases = data[1]
        scores = {"A_sd": {f"s{i}": v for i, v in enumerate([0] * 9 + [1])},
                  "B_doclens": {f"s{i}": v for i, v in enumerate([1] * 9 + [0])}}
        normal = paired_comparisons(cases, scores, ["A_sd", "B_doclens"], "formal")[0]
        repeat = paired_comparisons(cases, scores, ["A_sd", "B_doclens"], "formal")[0]
        reverse = paired_comparisons(cases, scores, ["B_doclens", "A_sd"], "formal")[0]
        self.assertEqual(normal, repeat)
        self.assertEqual(normal["bootstrap_replicates"], 20_000)
        self.assertEqual(normal["net_percentage_points"], 80)
        self.assertEqual((normal["cluster_bootstrap_ci95_low_pp"], normal["cluster_bootstrap_ci95_high_pp"]), (-100, 100))
        self.assertEqual(reverse["net_percentage_points"], -normal["net_percentage_points"])
        self.assertEqual(reverse["b_wins"], normal["b_losses"])
        self.assertEqual(reverse["cluster_bootstrap_ci95_low_pp"], -normal["cluster_bootstrap_ci95_high_pp"])

    def test_context_gain_over_baseline_does_not_replace_plain_control(self):
        report = analyze(fixture({"A_sd": [0, 0], "C_hybrid": [1, 1],
                                  "E_plain": [1, 1], "F_context": [1, 0]}))
        decision = report["decision"]
        self.assertEqual(decision["context_construction_vs_plain"]["assessment"], "no_positive_point_estimate")
        self.assertEqual(decision["context_vs_full_source_retrieval"]["net_percentage_points"], -50)
        self.assertEqual(decision["automatic_actions"], [])
        self.assertFalse(decision["sota_claim"])


class RuntimeAccountingTests(unittest.TestCase):
    def request_fixture(self):
        data = fixture({"B_doclens": [1]})
        row = data[2]["B_doclens"][0]
        row.update(calls=1, request_ids=["request1"], prompt_tokens=100,
                   completion_tokens=800, image_exposures=24, length_choices=1)
        rebind(data, "B_doclens", 0)
        start = dict(event="start", request_id="request1", sample_id="s0", arm="B_doclens",
                     split="formal", plan_sha256="plan", n=8, image_count=3, payload_sha256="payload")
        end = dict(start, event="end", outcome="received", status_code=200,
                   choices_count=8, finish_reasons=["stop"]*7+["length"],
                   usage=dict(prompt_tokens=100, completion_tokens=800))
        return data, [start, end]

    def test_one_http_eight_choices_usage_once_and_image_metrics_separate(self):
        data, events = self.request_fixture()
        report = attach_runtime_reporting(analyze(data), data[2], data[1], events, {})
        self.assertEqual(report["status"], "complete")
        cost = report["effects"]["formal"]["arms"]["B_doclens"]["request_accounting"]
        self.assertEqual((cost["physical_http_calls"], cost["requested_candidates"], cost["generated_candidates"]), (1, 8, 8))
        self.assertEqual(cost["choice_finish_counts"], {"stop": 7, "length": 1})
        self.assertEqual((cost["prompt_tokens"], cost["completion_tokens"]), (100, 800))
        self.assertEqual((cost["image_blocks_sent"], cost["candidate_image_exposures_requested"]), (3, 24))

    def test_unfinished_request_cannot_look_like_zero_cost_or_complete_effects(self):
        data, events = self.request_fixture()
        events.append(dict(events[0], request_id="pending"))
        report = attach_runtime_reporting(analyze(data), data[2], data[1], events, {})
        self.assertEqual(report["status"], "progress_only")
        self.assertNotIn("effects", report)
        cost = report["generation_cost_audit"]["by_split"]["formal"]["B_doclens"]
        self.assertEqual((cost["physical_http_calls"], cost["requested_candidates"]), (2, 16))
        self.assertEqual(cost["returned_candidates_observed"], 8)
        self.assertIsNone(cost["generated_candidates"])
        self.assertIsNone(cost["completion_tokens"])
        self.assertEqual(cost["completion_tokens_recorded_subtotal"], 800)

    def test_duplicate_receipt_and_aggregate_tampering_block_effects(self):
        for failure in ("duplicate", "usage", "header"):
            with self.subTest(failure=failure):
                data, events = self.request_fixture()
                if failure == "duplicate":
                    events.append(deepcopy(events[-1]))
                elif failure == "usage":
                    data[2]["B_doclens"][0]["completion_tokens"] *= 8
                    rebind(data, "B_doclens", 0)
                else:
                    events[-1]["n"] = 1
                report = attach_runtime_reporting(analyze(data), data[2], data[1], events, {})
                self.assertEqual(report["status"], "invalid_progress_only")
                self.assertNotIn("effects", report)

    def test_successful_auto_finish_is_not_step_budget_termination(self):
        result = dict(predicted_answer="yes", execution_status="success", final_finish_reason="stop")
        trace = dict(state=dict(done=True, candidate_answer=dict(answer="yes"),
                               verification=dict(accepted=True), budget=dict(step_used=17, max_steps=16),
                               history=[dict(action=dict(action_type="extract"))]*16+
                                       [dict(action=dict(action_type="finish"))]))
        report = docpilot_termination(result, trace)
        self.assertEqual(report["classification"], "native_terminal_accepted")
        self.assertEqual((report["decision_action_count"], report["finish_action_count"]), (16, 1))
        self.assertFalse(report["answer_returned_without_native_terminal"])

    def test_native_budget_candidate_is_described_without_reclassifying_answer(self):
        result = dict(predicted_answer="yes", execution_status="success", final_finish_reason="stop")
        trace = dict(state=dict(done=False, candidate_answer=dict(answer="yes"),
                               verification=None, budget=dict(step_used=16, max_steps=16),
                               history=[dict(action=dict(action_type="extract"))]*16))
        frozen = deepcopy(result)
        report = docpilot_termination(result, trace)
        self.assertEqual(report["classification"], "step_budget_reached_with_candidate")
        self.assertEqual(report["verification"], "absent")
        self.assertTrue(report["answer_returned_without_native_terminal"])
        self.assertEqual(result, frozen)
        trace["state"]["candidate_answer"]["answer"] = "changed"
        with self.assertRaisesRegex(ValueError, "differs"):
            docpilot_termination(result, trace)


class SourceInterventionTests(unittest.TestCase):
    def identity(self, sid="s0"):
        return dict(sample_id=sid, question_sha256="q"*64, pdf_sha256="a"*64)

    def cards(self, first, second="", *, identity=None, **metadata):
        return dict(identity or self.identity(), candidate_pages=[2, 1],
                    cards={"1": first, "2": second}, **metadata)

    def test_metadata_changes_do_not_create_a_text_intervention(self):
        e = self.cards("alpha", details=dict(rule="plain", source_offset=3))
        f = self.cards("alpha", details=dict(rule="context", source_offset=9))
        f["cards"]["999"] = "not a candidate; never rendered"
        self.assertNotEqual(digest(e), digest(f))
        descriptor = describe_source_cards(e, f, self.identity())
        self.assertEqual(descriptor["category"], "identical_nonempty")
        self.assertEqual(descriptor["changed_card_count"], 0)
        self.assertEqual(descriptor["plain_rendered_cards_sha256"], digest("Page 1: alpha\n\n"))

    def test_empty_and_actual_text_change_are_separate(self):
        blank = self.cards("")
        descriptor = describe_source_cards(blank, blank, self.identity())
        self.assertEqual(descriptor["category"], "both_empty")
        self.assertEqual(descriptor["both_empty_card_count"], 2)
        changed = describe_source_cards(self.cards("alpha"), self.cards("omega"), self.identity())
        self.assertEqual(changed["category"], "cards_changed")
        self.assertEqual(changed["changed_card_pages"], [1])
        with self.assertRaisesRegex(ValueError, "character budgets"):
            describe_source_cards(self.cards("alpha"), self.cards("longer"), self.identity())

    def test_only_frozen_file_contents_are_accepted(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bindings = {}
            for arm in ("E_plain", "F_context"):
                path = root / "cards" / arm / "s0.json"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps(self.cards("alpha")))
                bindings[str(path)] = sha(path)
            result = load_source_card_descriptors([self.identity()], root, bindings)
            self.assertEqual(result["s0"]["category"], "identical_nonempty")
            (root / "cards" / "F_context" / "s0.json").write_text(json.dumps(self.cards("omega")))
            with self.assertRaisesRegex(ValueError, "SHA mismatch"):
                load_source_card_descriptors([self.identity()], root, bindings)

    def subgroup_data(self):
        data = fixture({"E_plain": [0, 1, 1, 0], "F_context": [1, 0, 1, 1]})
        descriptors = {}
        pairs = [("alpha", "omega"), ("alpha", "omega"), ("", ""), ("alpha", "alpha")]
        for case, (e, f) in zip(data[1], pairs, strict=True):
            identity = self.identity(case["sample_id"])
            descriptors[case["sample_id"]] = describe_source_cards(
                self.cards(e, identity=identity), self.cards(f, identity=identity), identity)
        return data, descriptors

    def test_full_denominator_is_preserved_and_identical_text_noise_is_visible(self):
        data, descriptors = self.subgroup_data()
        summary = attach_source_intervention_reporting(analyze(data), descriptors, data[1], data[3])
        self.assertEqual(summary["effects"]["formal"]["n"], 4)
        report = summary["source_intervention"]
        self.assertFalse(report["confirmatory"])
        self.assertFalse(report["grouping_uses_predictions_or_scores"])
        groups = report["by_split"]["formal"]["groups"]
        changed = groups["cards_changed"]["paired_F_minus_E"]
        self.assertEqual((changed["n"], changed["b_wins"], changed["b_losses"], changed["net_correct"]), (2, 1, 1, 0))
        self.assertEqual(groups["identical_nonempty"]["paired_F_minus_E"]["net_correct"], 1)
        self.assertEqual(groups["both_empty"]["paired_F_minus_E"]["net_correct"], 0)
        self.assertTrue(report["by_split"]["formal"]["primary_pair_totals_reconstructed"])

    def test_incomplete_run_has_source_descriptors_but_no_subgroup_scores(self):
        data, descriptors = self.subgroup_data()
        data[3].pop()
        summary = attach_source_intervention_reporting(analyze(data), descriptors, data[1], data[3])
        self.assertEqual(summary["status"], "progress_only")
        self.assertNotIn("effects", summary)
        for group in summary["source_intervention"]["by_split"]["formal"]["groups"].values():
            self.assertNotIn("paired_F_minus_E", group)
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            write_report(target, summary)
            with (target / "source_strata_paired.csv").open() as file:
                self.assertEqual(list(csv.DictReader(file)), [])


class CompletedMethodViewTests(unittest.TestCase):
    def data(self):
        plain = [i % 2 for i in range(160)]
        context = [1, *plain[1:]]
        data = fixture({"A_sd": [1]*160, "B_doclens": [0]*160, "C_hybrid": [0]*160,
                        "D_docpilot": [0]*160, "E_plain": plain, "F_context": context})
        # The two slower arms remain eligible and have only two completed cases.
        for arm in ("B_doclens", "D_docpilot"):
            data[2][arm] = data[2][arm][:2]
        data[3][:] = [g for g in data[3] if g["arm"] in COMPLETED_METHOD_VIEW_ARMS or g["sample_id"] in ("s0", "s1")]
        return data

    def view(self, data):
        return analyze_data(*data, plan_sha256="original-six-arm-plan",
                            splits=("formal",), report_view_arms=COMPLETED_METHOD_VIEW_ARMS)

    def bound_data(self):
        data = self.data()
        for values in data[2].values():
            for row in values:
                row["plan_sha256"] = "original-six-arm-plan"
        for row in data[3]:
            row["plan_sha256"] = "original-six-arm-plan"
            case = next(c for c in data[1] if c["sample_id"] == row["sample_id"])
            generation = next(g for g in data[2][row["arm"]] if g["sample_id"] == row["sample_id"])
            row["generation_fingerprint"] = generation_fingerprint(generation, case)
        return data

    def test_complete_four_methods_report_160_while_original_six_arm_run_is_incomplete(self):
        data = self.bound_data()
        original_plan = deepcopy(data[0])
        original_results = deepcopy(data[2])
        report = self.view(data)
        self.assertEqual(report["status"], "complete")
        self.assertEqual(report["planned_arms"], original_plan["arms"])
        self.assertEqual(report["formal_arms"], original_plan["arms"])
        self.assertEqual(report["report_view_arms"], list(COMPLETED_METHOD_VIEW_ARMS))
        self.assertEqual(report["plan_sha256"], "original-six-arm-plan")
        self.assertEqual(report["eligibility"], {})
        self.assertFalse(report["report_view"]["study_plan_or_eligibility_changed"])
        self.assertTrue(report["report_view"]["full_study_continues"])
        self.assertFalse(report["decision"]["six_method_ranking_provided"])
        self.assertEqual(set(report["effects"]["formal"]["arms"]), set(COMPLETED_METHOD_VIEW_ARMS))
        self.assertTrue(all(a["n"] == 160 for a in report["effects"]["formal"]["arms"].values()))
        pair = next(p for p in report["effects"]["formal"]["paired"] if p["arm_a"] == "E_plain" and p["arm_b"] == "F_context")
        self.assertEqual((pair["n"], pair["b_wins"], pair["b_losses"], pair["net_percentage_points"]), (160, 1, 0, .625))
        original = analyze_data(*data, plan_sha256="original-six-arm-plan", splits=("formal",))
        self.assertEqual(original["status"], "progress_only")
        self.assertNotIn("effects", original)
        self.assertEqual(data[0], original_plan)
        self.assertEqual(data[2], original_results)

    def test_each_view_arm_missing_one_label_withholds_all_effects(self):
        for arm in COMPLETED_METHOD_VIEW_ARMS:
            with self.subTest(arm=arm):
                data = self.bound_data()
                data[3][:] = [g for g in data[3] if (g["arm"], g["sample_id"]) != (arm, "s159")]
                report = self.view(data)
                self.assertEqual(report["status"], "progress_only")
                self.assertNotIn("effects", report)
                self.assertNotIn("observed_accuracy_leaders", report["decision"])

    def test_stale_or_unresolved_view_label_cannot_satisfy_completion(self):
        for failure in ("stale", "unresolved"):
            with self.subTest(failure=failure):
                data = self.bound_data()
                label = next(g for g in data[3] if g["arm"] == "F_context")
                if failure == "stale":
                    label["generation_fingerprint"] = "different-run"
                else:
                    label.update(unresolved_judge=True, score=None)
                self.assertNotIn("effects", self.view(data))

    def test_reporting_arms_cannot_be_selected_adaptively(self):
        data = self.bound_data()
        with self.assertRaisesRegex(ValueError, "fixed A/C/E/F"):
            analyze_data(*data, plan_sha256="original-six-arm-plan", splits=("formal",),
                         report_view_arms=("A_sd", "B_doclens", "E_plain", "F_context"))


if __name__ == "__main__":
    unittest.main()
