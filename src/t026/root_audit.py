"""Independent raw-score arithmetic and preservation check for T026."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from src.t026.setup import ROOT, OUT, sha, verify


def load(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def audit():
    checks = []

    def require(condition, label):
        if not condition:
            raise AssertionError(label)
        checks.append(label)

    control = load(OUT / "control_design_audit.json")
    interaction = load(OUT / "interaction_audit.json")
    working = load(OUT / "working_variant.json")
    independent = load(OUT / "independent_working_audit.json")
    require(control["passed"] and independent["passed"], "agent audits passed")
    protected = verify()
    require(protected["passed"], "all initially protected tracked and untracked bytes unchanged")

    scores = {}
    for method in ("sd", "sdp"):
        rr = rows(ROOT / f"research/results/T021/revision_v2/formal/{method}/scores.jsonl")
        require(len(rr) == len({r["sample_id"] for r in rr}) == 1091, f"{method}: 1091 unique original labels")
        scores[method] = {r["sample_id"]: int(r["score"] == 1) for r in rr}
    cohort = {r["sample_id"] for r in rows(ROOT / "research/results/T023/cohort.jsonl")}
    all_ids = set(scores["sd"])
    require(set(scores["sdp"]) == all_ids and len(cohort) == 80, "sample identity joins")
    independent_pairings = {}
    for name, ids in (("full1091", all_ids), ("pilot80", cohort), ("omitted_questions1011", all_ids - cohort)):
        sdp = sum(scores["sdp"][sid] for sid in ids)
        sd = sum(scores["sd"][sid] for sid in ids)
        wins = sum(scores["sdp"][sid] > scores["sd"][sid] for sid in ids)
        losses = sum(scores["sdp"][sid] < scores["sd"][sid] for sid in ids)
        expected = control["historical_pairings"][name]
        require((len(ids), sdp, sd, wins, losses, sdp - sd) == (
            expected["n"], expected["first_correct"], expected["second_correct"],
            expected["wins"], expected["losses"], expected["net"]), f"raw old labels reproduce {name}")
        independent_pairings[name] = dict(n=len(ids), sdp=sdp, sd=sd, wins=wins, losses=losses, net=sdp-sd)
    require(independent_pairings["pilot80"]["net"] == 0, "old pilot contains zero net advantage")
    require(independent_pairings["omitted_questions1011"]["net"] == 36, "all fixed net advantage outside pilot")

    stage = {group: Counter() for group in ("pilot18", "omitted206")}
    for row in rows(ROOT / "research/results/T025/reviewed224.jsonl"):
        sid = row["sample_id"]
        group = "pilot18" if sid in cohort else "omitted206"
        # Only existing score labels determine the signed descriptive balance.
        stage[group][row["primary_stage"]] += scores["sdp"][sid] - scores["sd"][sid]
    for group, values in stage.items():
        for key, value in values.items():
            require(value == control["historical_discordance_stage_coverage"][group]["stages"][key]["net"],
                    f"raw score + old path annotation reproduce {group}/{key}")
    require(all(stage["pilot18"][key] == 0 for key in ("execution", "select", "read")),
            "pilot lacks all three positive stage balances")

    old_keys = None
    cell_scores = {}
    for name, data in interaction["cells"].items():
        rr = rows(ROOT / data["score"])
        keys = [(r["doc_id"], r["question"], tuple(sorted(r["evidence_pages"]))) for r in rr]
        require(len(rr) == len(set(keys)) == 1091, f"{name}: no duplicate identity collapse")
        values = {key: int(r["score"] == 1 and not r.get("error")) for key, r in zip(keys, rr)}
        if old_keys is None:
            old_keys = set(keys)
        require(set(keys) == old_keys, f"{name}: full paired identities")
        require(sum(values.values()) == data["correct"], f"{name}: raw score count reproduced")
        cell_scores[name] = values
    sums = {name: sum(values.values()) for name, values in cell_scores.items()}
    require([sums[k] for k in ("A0", "A1", "A2", "A3")] == [692, 682, 683, 699], "all historical cell totals")
    contrast = sum(cell_scores["A0"][key] - cell_scores["A1"][key] - cell_scores["A2"][key]
                   + cell_scores["A3"][key] for key in old_keys)
    require(contrast == 26, "actual paired interaction is 26, not all-on minus all-off")
    require(abs(100 * contrast / 1091 - interaction["effects"]["retry_cap_interaction"]["effect_pp"]) < 1e-10,
            "interaction point estimate reproduced")
    ci = interaction["effects"]["retry_cap_interaction"]["document_cluster_bootstrap_percentile_ci95_pp"]
    require(ci[0] < 0 < ci[1], "interaction remains unconfirmed")
    require(not control["factorial_coverage"]["interaction_identifiable"], "summary/candidate missing cell retained")
    require(control["factorial_coverage"]["official_summary_online_candidates"] == [], "missing common-condition cell not fabricated")
    require(control["actual_candidate_exposure"] == dict(changed_set=25, unchanged_set=55,
            short_all_pages=48, long_same_set=7), "actual candidate exposure denominator")
    require(working["contract_check"]["passed"], "working contract passed")
    require(working["changed_agent_settings"] == {
        "max_pages": {"historical": 9, "working": 0},
        "max_call_retries": {"historical": 3, "working": 1}}, "exactly requested working changes")
    require(working["historical_results_applicable"] is False, "working variant has no inherited score")
    require(not (ROOT / "research/results/T026/working_runs").exists(), "no actual working run performed")

    inputs = {}
    for name, expected in control["inputs"].items():
        inputs[Path(name)] = expected
    for name, expected in interaction["input_manifest"].items():
        path = Path(name)
        if not path.is_absolute():
            path = ROOT / path
        expected_hash = expected["sha256"]
        if path in inputs:
            require(inputs[path] == expected_hash, f"shared binding agrees: {path.name}")
        inputs[path] = expected_hash
    for path, expected in inputs.items():
        require(sha(path) == expected, f"source hash current: {path}")
    for record in (control, interaction):
        require(record["new_generation_calls"] == record["new_judge_calls"] == record["new_encoder_calls"] == 0,
                "read-only audit call counters")
    bindings = {str(path.relative_to(ROOT)): sha(path) for path in (
        OUT / "control_design_audit.json", OUT / "interaction_audit.json", OUT / "working_variant.json",
        OUT / "independent_working_audit.json", ROOT / "research/reports/T026_report.md",
        Path(__file__), OUT / "baseline_snapshot.json")}
    result = dict(passed=True, assertions=len(checks), checks=checks, protected=protected,
                  independent_raw_pairings=independent_pairings,
                  independent_raw_t010_cells=sums, independent_interaction_count=contrast,
                  unique_source_hashes_verified=len(inputs), bound_outputs=bindings,
                  new_generation_calls=0, new_judge_calls=0, new_encoder_calls=0, gpu_calls=0,
                  fixed_baseline_rerun=False)
    (OUT / "root_audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("passed", "assertions", "protected", "unique_source_hashes_verified")}))


if __name__ == "__main__":
    audit()
