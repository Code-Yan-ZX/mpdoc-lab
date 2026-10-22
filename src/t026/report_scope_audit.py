"""Read-only numerical and interpretation checks for the final T026 report."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T026"
REPORT = ROOT / "research/reports/T026_report.md"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    bound_report_sha256 = sha(REPORT)
    report = REPORT.read_text()
    inputs = [OUT / name for name in (
        "control_design_audit.json", "interaction_audit.json", "working_variant.json")]
    inputs += [ROOT / name for name in (
        "research/results/T025/summary_resource_audit.json",
        "src/t026/control_design.py", "src/t026/interaction_audit.py",
        "src/t026/working_variant.py", "src/t026/working_variant_check.py",
        "pipeline/run_sdp_working.py", "src/t021/worker.py", "src/t021/baselines.py",
        "src/t021/response.py", "src/t021_revision/response.py", "src/t021_revision/reextract.py",
        "src/t026/report_scope_audit.py",
    )]
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in inputs}
    control, interaction, working = [json.loads(path.read_text()) for path in inputs[:3]]
    summary = json.loads(inputs[3].read_text())
    checks, issues = [], []

    def require(condition, label):
        checks.append({"check": label, "passed": bool(condition)})
        if not condition:
            issues.append({"severity": "error", "issue": label})

    def says(text, label):
        require(text in report, label)

    require(control["passed"], "control-design audit passed")
    require(working["contract_check"]["passed"], "working-configuration contract passed")
    for name, label in (("full1091", "全量"), ("pilot80", "T023/T024原80题"),
                        ("omitted_questions1011", "未入样题")):
        row = control["historical_pairings"][name]
        net = f"{row['net']:+d}" if row["net"] else "0"
        says(f"| {label} | {row['n']} | {row['first_correct']} | {row['second_correct']} | "
             f"{row['wins']}/{row['losses']} | {net} |", "historical fixed-score table: " + name)
    documents = control["historical_pairings"]
    require((documents["pilot_documents_all_questions"]["n"], documents["pilot_documents_all_questions"]["net"],
             documents["unselected_documents_all_questions"]["n"], documents["unselected_documents_all_questions"]["net"])
            == (684, 12, 407, 24), "selected-document and omitted-document descriptive totals")
    for group, expected in (("pilot18", [0, 0, 0, -2, 1, 1]),
                            ("omitted206", [17, 13, 7, 0, -1, 0])):
        stages = control["historical_discordance_stage_coverage"][group]["stages"]
        require([stages[key]["net"] for key in ("execution", "select", "read", "use", "answerability", "unknown")]
                == expected, "stage nets and coverage: " + group)
    require(control["actual_candidate_exposure"] == {
        "changed_set": 25, "unchanged_set": 55, "short_all_pages": 48, "long_same_set": 7},
        "actual candidate intervention affects 25 sets; 55 remain unchanged")
    require(control["factorial_coverage"]["official_summary_online_candidates"] == []
            and control["factorial_coverage"]["interaction_identifiable"] is False,
            "summary-by-candidate fourth cell is absent and interaction unidentified")
    pairs = control["primary_pilot_pairings"]
    require([(pairs[name]["first_correct"], pairs[name]["second_correct"])
             for name in ("T023", "T024")] == [(48, 47), (49, 49)], "primary pilot cell scores")
    repeat = control["repeated_local_cache_wire"]["all"]["equality_counts"]
    repeat_rows = [("same_navigation_request", "完整导航请求（包括显式seed）"),
                   ("same_navigation_output", "导航输出"), ("same_qa_pages", "QA页集合"),
                   ("same_qa_page_order", "QA页顺序"), ("same_qa_request", "完整QA请求"),
                   ("same_qa_output", "完整QA输出"), ("same_final_answer", "终答文本"),
                   ("same_score", "最终分数")]
    for key, label in repeat_rows:
        says(f"| {label} | {repeat[key]} |", "repeated public-cell equality count: " + key)
    pair = control["repeated_local_cache_pairing_T024_minus_T023"]
    require((pair["wins"], pair["losses"], pair["first_correct"], pair["second_correct"])
            == (3, 2, 49, 48), "public-cell score flips are 3 wins and 2 losses")
    same = control["pilot_candidate_swap_wire"]["same_candidates"]
    require(len(same["same_navigation_input_discordant_scores"]) == 5
            and len(same["same_qa_input_discordant_scores"]) == 2,
            "unchanged T024 navigation has 5 score flips; 2 also have identical QA requests")
    for method in ("sd", "sdp"):
        old = control["old80_wire_scope"][method]
        require((old["cases"], old["calls"], old["actual_seed_present"], old["actual_qa_events"])
                == (80, 240, 0, 80), "historical pilot physical-prefix and actual-seed scope: " + method)
    require(len(control["old80_wire_scope"]["sd"]["qa_above9_ids"]) == 11
            and control["old80_wire_scope"]["sd"]["qa_max_images"] == 29,
            "historical SD pilot has 11 QA requests above nine pages, maximum 29")
    require(control["old80_wire_scope"]["sdp"]["same_navigation_as_local_pilot_except_seed"] == 80,
            "old local navigation equals pilot outside the newly explicit seed")
    for name, expected in (("T023", [-.075, .1]), ("T024", [-.075, .075])):
        require(pairs[name]["registered_document_cluster_bootstrap95"] == expected,
                "registered pilot confidence interval: " + name)
        require(expected[0] < 36 / 1091 < expected[1], "pilot interval includes full-system 3.30pp: " + name)

    cells = interaction["cells"]
    require([cells[key]["correct"] for key in ("A0", "A1", "A2", "A3")]
            == [692, 682, 683, 699], "T010 complete four-cell original-score counts")
    effect_rows = [
        ("retry_enabled_given_cap9", "重试，在页帽9下"),
        ("retry_enabled_given_no_cap", "重试，在无页帽下"),
        ("cap9_enabled_given_retry3", "页帽，在最多3次尝试下"),
        ("cap9_enabled_given_retry1", "页帽，在仅1次尝试下"),
        ("retry_enabled_average", "重试因子平均"),
        ("cap9_enabled_average", "页帽因子平均"),
        ("retry_cap_interaction", "真正交互：692−682−683+699"),
        ("both_enabled_minus_both_disabled", "两项全开−两项全关（不是交互）"),
    ]
    for key, label in effect_rows:
        effect = interaction["effects"][key]
        low, high = effect["document_cluster_bootstrap_percentile_ci95_pp"]
        text = (f"| {label} | {effect['signed_correct_count_contrast']:+g} | "
                f"{effect['effect_pp']:+.2f} | [{low:+.2f},{high:+.2f}] |")
        says(text.replace("-", "−"), "T010 conditional/average/interaction estimate and interval: " + key)
        require(low < 0 < high and not effect["ci_excludes_zero"], "T010 effect is not confirmed: " + key)
    require((interaction["bootstrap"]["documents"], interaction["bootstrap"]["rows"],
             interaction["bootstrap"]["replicates"], interaction["bootstrap"]["seed"])
            == (135, 1091, 100000, 20261022), "paired document-cluster bootstrap scope")
    mechanisms = interaction["t021_actual_mechanisms"]
    require(mechanisms["discordant_pairs_with_extra_outer_retry_http_calls"] == 0
            and mechanisms["physical_requests_per_discordant_pair_per_method"] == 3,
            "no direct outer retry recovery among any of the 224 fixed discordances")
    cap, rest = mechanisms["cap_actually_removed_pages_discordant_cases"], mechanisms["cap_did_not_remove_pages_discordant_cases"]
    require((cap["count"], cap["directions"]["sdp_win"], cap["directions"]["sdp_loss"],
             rest["count"], rest["directions"]["sdp_win"], rest["directions"]["sdp_loss"])
            == (20, 5, 15, 204, 125, 79), "cap event and complement descriptive counts")
    retry = mechanisms["unique_full_cohort_qa_retry_case"]
    require((retry["sample_id"], retry["original_result_calls"], retry["unchanged_old_scores"])
            == ("mmlb-1072", 4, {"sd": 0, "sdp": 0}), "only full-cohort QA retry is an unchanged both-wrong case")
    require(len(interaction["t010_to_t021_nontransportability"]) >= 6,
            "T010 nontransportability is supported by multiple actual execution-contract differences")
    resources = summary["global_existing_resource_inventory"]["sd"]["counts"]
    require((resources["exact_placeholder_pages"], resources["empty_pages"]) == (271, 12),
            "historical reproduced SD summary resource quality counts")
    require(working["changed_agent_settings"] == {
        "max_pages": {"historical": 9, "working": 0},
        "max_call_retries": {"historical": 3, "working": 1}}, "working entry changes only cap and outer attempt limit")
    require(working["contract_check"]["actual_worker_executed"] is False
            and working["historical_results_applicable"] is False,
            "working entry has no fresh accuracy and cannot inherit historical 36")
    require(working["contract_check"]["agent_semantics"] == {
        "fake_selected_pages": 20, "working_rendered_pages": 20,
        "historical_cap_rendered_pages": 9, "failed_qa_outer_attempts": 1,
        "failed_retrieval_outer_attempts": 1}, "working entry fake-call semantic checks")

    # These are interpretation checks of statements read in full by the
    # reviewer, not a new judge of any original task answer.
    for text, label in [
        ("不能把两次80题的“未确认”解释成全量组件效应为零", "nonconfirmation is not equivalence or uselessness"),
        ("这不是按结果挑样或删除输题", "metadata sample validity is retained"),
        ("不能相加这两个条件效应，不能识别摘要×候选交互", "conditional pilot effects are not added causally"),
        ("它不是只改变摘要长短的实验", "summary resource exchange is not length-only ablation"),
        ("不能据此断言全量+36全部来自随机性", "observed execution variation is not attributed all 36 gains"),
        ("这是路径共现，不能当成页帽消融", "cap events are association, not identified removal effects"),
        ("不能移植为当前36题的贡献", "historical T010 interaction is not transplanted to T021"),
        ("不能把旧状态未知写成已证不同", "historical thinking flag is unknown rather than asserted different"),
        ("取消是用户指定的简化决策", "removal decision is distinguished from proof of ineffectiveness"),
        ("运行时v1终答提取，不会自动执行离线revision-v2", "working entry online-v1 versus offline-v2 extraction boundary explicit"),
        ("本轮没有生成或评分，因此没有v1/v2混用的新成绩", "no new accuracy or automatic evaluation promise"),
        ("现有数据仍不能给摘要/候选/页帽组合一个可验证的36题因果分解", "remaining causal identification gap retained"),
    ]:
        says(text, label)
    for name, expected in hashes.items():
        require(sha(ROOT / name) == expected, "bound input unchanged during scope review: " + name)
    require(sha(REPORT) == bound_report_sha256, "report unchanged during scope review")
    result = {
        "version": "T026_final_report_scope_audit_v1",
        "passed": not issues,
        "reviewed_at_utc": datetime.now(timezone.utc).isoformat(),
        "report": str(REPORT.relative_to(ROOT)), "report_sha256": bound_report_sha256,
        "input_sha256": hashes,
        "checks": checks, "assertions": len(checks), "issues": issues,
        "review_scope": "Report claims and numerical tables against bound T026 audits plus the T025 resource audit; no new answer correctness judgments.",
        "extraction_boundary": "Work configuration preserves online T021 v1 control/extraction; fixed 628/664 are offline common-v2 scores. No fresh outputs or score exist.",
        "reproduction_command": "python3 -m src.t026.report_scope_audit",
        "new_generation_calls": 0, "new_judge_calls": 0, "new_encoder_calls": 0, "gpu_used": False,
    }
    (OUT / "report_scope_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"passed": result["passed"], "assertions": len(checks), "report_sha256": result["report_sha256"], "issues": issues}, ensure_ascii=False))
    if issues:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
