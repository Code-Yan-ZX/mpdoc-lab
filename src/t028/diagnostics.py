"""Describe actual treatment activation and old/new endpoint agreement; no API.

These are diagnostic counts, not additional tests or population estimates.
Run after the frozen generation and grading plans have completed.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T028"
ARMS = [f"s{s}c{c}p{p}" for s in (0, 1) for c in (0, 1) for p in (0, 1)]


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    plan = json.loads((OUT / "plan.json").read_text())
    cases = {row["sample_id"]: row for row in rows(OUT / "cohort.jsonl")}
    result_paths = sorted((OUT / "arms").glob("r*/*/results.jsonl"))
    results = {(r["sample_id"], r["replica"], r["arm"]): r
               for path in result_paths for r in rows(path)}
    scores = {(r["sample_id"], r["replica"], r["arm"]): r
              for r in rows(OUT / "judgments.jsonl")}
    expected = {(sid, rep, arm) for sid, c in cases.items()
                for rep in c["replicas"] for arm in ARMS}
    if set(results) != expected or set(scores) != expected or len(expected) != 320:
        raise RuntimeError("All 320 frozen generation and score rows are required")
    if any(r.get("unresolved_judge") or r.get("score") not in (0, 1) for r in scores.values()):
        raise RuntimeError("This descriptive export requires resolved binary scores")
    value = lambda sid, arm: scores[sid, 1, arm]["score"]
    cap = {}
    for s in (0, 1):
        for c in (0, 1):
            low, high = f"s{s}c{c}p0", f"s{s}c{c}p1"
            changed = [sid for sid in cases
                       if results[sid, 1, low]["pages_for_qa"] != results[sid, 1, high]["pages_for_qa"]]
            for sid in cases:
                # P is applied after navigation; no separate stochastic navigation.
                bind = lambda arm: next(b["request_id"] for b in results[sid, 1, arm]["logical_physical_bindings"]
                                        if b["stage"] == "retrieval")
                if bind(low) != bind(high):
                    raise AssertionError("Cap pair must share the same navigation response")
            cap[f"S{s}C{c}"] = dict(
                changed_QA_pages_n=len(changed), changed_case_ids=changed,
                net_correct=sum(value(sid, high)-value(sid, low) for sid in cases),
                positive_ids=[sid for sid in cases if value(sid, high)>value(sid, low)],
                negative_ids=[sid for sid in cases if value(sid, high)<value(sid, low)])
    transitions = {}
    for arm, old_name in (("s0c0p0", "sd"), ("s1c1p1", "sdp")):
        table = Counter((cases[sid]["historical_scores"][old_name], value(sid, arm)) for sid in cases)
        transitions[arm] = dict(
            historical_correct=sum(c["historical_scores"][old_name] for c in cases.values()),
            diagnostic_correct=sum(value(sid, arm) for sid in cases),
            old0_new0=table[0, 0], old0_new1=table[0, 1],
            old1_new0=table[1, 0], old1_new1=table[1, 1],
            changed_ids=[sid for sid in cases if cases[sid]["historical_scores"][old_name] != value(sid, arm)])
    old_stage = {}
    stage_for = lambda case: case["old_primary_stage"] or "historical_both_control"
    for stage in sorted({stage_for(c) for c in cases.values()}):
        ids = [sid for sid, case in cases.items() if stage_for(case) == stage]
        old_stage[stage] = dict(
            n=len(ids), case_ids=ids,
            historical_net=sum(cases[sid]["historical_scores"]["sdp"]-cases[sid]["historical_scores"]["sd"] for sid in ids),
            diagnostic_net=sum(value(sid, "s1c1p1")-value(sid, "s0c0p0") for sid in ids))
    prior_cohort = ROOT / "research/results/T023/cohort.jsonl"
    prior_ids = {row["sample_id"] for row in rows(prior_cohort)}
    shared_ids = [sid for sid in cases if sid in prior_ids]
    output = dict(
        version="T028_descriptive_diagnostics_v1", plan_sha256=sha(OUT / "plan.json"),
        expected_jobs=plan["expected_jobs"], primary_replica=1,
        candidate_sets_differ_n=sum(c["candidate_sets_differ"] for c in cases.values()),
        historical_cap_changed_case_ids=[sid for sid, c in cases.items() if c["old_cap_removed_pages"]],
        actual_cap_activation=cap, old_new_endpoint_agreement=transitions,
        overlap_with_T023_T024_fixed80=dict(n=len(shared_ids), case_ids=shared_ids,
                                           new_cases_outside_prior80=len(cases)-len(shared_ids)),
        by_historical_primary_stage=old_stage,
        interpretation="Descriptive counts in the frozen diagnostic cohort only; historical endpoint scores are unchanged. New executions can differ from old executions. Stage labels are old observational labels, not component causal attribution.",
        sources=[dict(path=str(p), sha256=sha(p)) for p in
                 [OUT / "plan.json", OUT / "cohort.jsonl", OUT / "judgments.jsonl", prior_cohort, *result_paths]])
    path = OUT / "diagnostic_details.json"
    path.write_text(json.dumps(output, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"output": str(path), "cap_activation": cap, "endpoint_agreement": transitions}, ensure_ascii=False))


if __name__ == "__main__":
    main()
