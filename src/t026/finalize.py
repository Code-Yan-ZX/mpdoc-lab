"""Bind completed T026 read-only findings, checks and unscored work settings."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from src.t026.setup import ROOT, OUT, sha


def load(name):
    return json.loads((OUT / name).read_text())


def check_bindings(bindings):
    for name, expected in bindings.items():
        path = Path(name)
        if not path.is_absolute():
            path = ROOT / path
        if sha(path) != expected:
            raise RuntimeError(f"Stale audit binding: {name}")


def main():
    audit_names = ["control_design_audit.json", "root_audit.json",
                   "independent_working_audit.json", "report_scope_audit.json"]
    audits = {name: load(name) for name in audit_names}
    if not all(value["passed"] for value in audits.values()):
        raise RuntimeError("A required audit is incomplete")
    scope = audits["report_scope_audit.json"]
    if sha(ROOT / scope["report"]) != scope["report_sha256"]:
        raise RuntimeError("Report changed after independent review")
    check_bindings(scope["input_sha256"])
    check_bindings(audits["root_audit.json"]["bound_outputs"])
    check_bindings(audits["independent_working_audit.json"]["bound_source_and_receipt_sha256"])
    working = load("working_variant.json")
    if not working["contract_check"]["passed"] or working["historical_results_applicable"]:
        raise RuntimeError("Working configuration contract or score boundary failed")
    if (OUT / "working_runs").exists():
        raise RuntimeError("Unexpected real working run")
    paths = [p for base in (ROOT / "src/t026", OUT) for p in base.glob("*") if p.is_file()]
    paths += [ROOT / name for name in (
        "pipeline/run_sdp_working.py", "research/protocols/T026_control_design_audit.md",
        "research/reports/T026_report.md", "README.md", "research/STATUS.md",
        "research/USER_DIRECTIVES.md", "research/reports/EXPERIMENT_REVIEW.md")]
    paths = [p for p in paths if p.name not in {"artifact_manifest.json", "completion.json", "publication.json"}]
    if any(path.stat().st_size >= 50 * 1024 * 1024 for path in paths):
        raise RuntimeError("Artifact exceeds repository limit")
    artifacts = {str(path.relative_to(ROOT)): dict(sha256=sha(path), bytes=path.stat().st_size)
                 for path in sorted(paths)}
    manifest = dict(task="T026", artifacts=artifacts,
                    excluded_to_avoid_circular_hashes=["artifact_manifest.json", "completion.json", "publication.json"])
    (OUT / "artifact_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    completion = dict(
        task="T026", status="DONE", completed_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        fixed_baseline=dict(cases=1091, sd_correct=628, sdp_correct=664, unchanged=True, rerun=False),
        audit_findings=dict(pilot_original_net=0, omitted_questions_net=36, actual_candidate_treated=25,
            common_condition_summary_candidate_cells=3, missing_cell="official_summary_online_candidates",
            common_cell_score_flips=5, old_sd_pilot_qa_over9=11, current_discordant_extra_retry_pairs=0,
            historical_retry_cap_interaction_pp=load("interaction_audit.json")["effects"]["retry_cap_interaction"]["effect_pp"],
            historical_interaction_confirmed=False, full36_component_causal_attribution_complete=False),
        working_variant=dict(entry="pipeline/run_sdp_working.py", max_pages=0, max_call_retries=1,
            real_run_invoked=False, scored=False, inherits_old_score=False),
        protected=audits["root_audit.json"]["protected"],
        audits={name: dict(sha256=sha(OUT / name), assertions=value["assertions"], passed=True)
                for name, value in audits.items()},
        artifact_manifest_sha256=sha(OUT / "artifact_manifest.json"), artifact_count=len(artifacts),
        report_sha256=scope["report_sha256"], new_generation_calls=0, new_judge_calls=0,
        new_encoder_calls=0, gpu_calls=0, new_methods_tested=False)
    (OUT / "completion.json").write_text(json.dumps(completion, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(status="DONE", artifacts=len(artifacts), required_audits=len(audits),
                          fixed_baseline_rerun=False, inference_calls=0)))


if __name__ == "__main__":
    main()
