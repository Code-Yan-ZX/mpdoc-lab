"""Report the fixed A/C/E/F completed-method view of the original T045 study.

Every selected method needs all 160 formal generations and correctly bound,
settled judgments. Otherwise this writes progress only. The original plan,
eligibility, model/judge settings and continuing B/D runs are never modified.
No model or evaluator requests are made.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.t045.analysis import COMPLETED_METHOD_VIEW_ARMS, analyze_directory, write_report
from src.t045.common import OUT, sha


def completed_view(directory: Path = OUT) -> dict:
    """Use the unchanged original plan and its original generation fingerprints."""
    return analyze_directory(Path(directory), split="formal", report_view_arms=COMPLETED_METHOD_VIEW_ARMS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT, help="Original experiment output directory")
    args = parser.parse_args()
    destination = args.out / "completed_method_view"
    try:
        summary = completed_view(args.out)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        plan_path = args.out / "plan.json"
        try:
            original_plan = json.loads(plan_path.read_text())
            original_hash = sha(plan_path)
        except (ValueError, OSError):
            original_plan, original_hash = {}, None
        summary = dict(
            experiment="T045", status="invalid_progress_only", research_only=True,
            plan_sha256=original_hash, planned_arms=original_plan.get("arms"),
            report_view_arms=list(COMPLETED_METHOD_VIEW_ARMS),
            requested_splits=["formal"], validation_errors=[f"{type(exc).__name__}: {exc}"],
            report_view=dict(kind="fixed_completed_method_view_of_original_six_arm_study",
                             study_plan_or_eligibility_changed=False, full_study_continues=True,
                             six_method_ranking_provided=False),
            decision=dict(status="withheld_incomplete_or_invalid", automatic_actions=[], sota_claim=False,
                          comparison_scope="fixed_completed_method_view_of_original_six_arm_study",
                          recommendation="Resolve missing or invalid records before comparing the four complete methods."),
        )
    summary["reporting_script_sha256"] = sha(__file__)
    summary["reporting_analysis_sha256"] = sha(ROOT / "src/t045/analysis.py")
    write_report(destination, summary)
    print(json.dumps(dict(status=summary["status"], report_view_arms=list(COMPLETED_METHOD_VIEW_ARMS),
                          original_plan_sha256=summary.get("plan_sha256"),
                          summary_path=str(destination / "summary.json"),
                          validation_errors=summary.get("validation_errors", [])), ensure_ascii=False))


if __name__ == "__main__":
    main()
