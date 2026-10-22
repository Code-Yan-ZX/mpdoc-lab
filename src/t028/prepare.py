"""Freeze the user-requested quick 36-case SD-change factorial diagnosis."""
from __future__ import annotations
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T028"
ART = Path("/home/yzx/doct/artifacts")
QUOTAS = {
    "local_win": dict(execution=6, select=5, read=3, use=2, answerability=1, unknown=1),
    "local_loss": dict(execution=3, select=3, read=1, use=3, answerability=1, unknown=1),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def rank(case):
    return hashlib.sha256(("T028-quick36-20261022|" + case["sample_id"] + "|" +
                           case["input"]["doc_id"]).encode()).hexdigest()


def initialize():
    if (OUT / "plan.json").exists():
        raise RuntimeError("T028 plan is immutable; do not overwrite")
    OUT.mkdir(parents=True, exist_ok=True)
    cohort = rows(ROOT / "research/results/T021/cohort.jsonl")
    original = {}
    scores = {}
    inputs = [ROOT / "research/results/T021/cohort.jsonl",
              ROOT / "research/results/T025/reviewed224.jsonl", ROOT / "research/results/T026/interaction_audit.json"]
    for method in ("sd", "sdp"):
        base = ROOT / f"research/results/T021/revision_v2/formal/{method}"
        original[method] = {r["sample_id"]: r for r in rows(base / "results.jsonl")}
        scores[method] = {r["sample_id"]: int(r["score"] == 1) for r in rows(base / "scores.jsonl")}
        inputs += [base / "results.jsonl", base / "scores.jsonl"]
    reviews = {r["sample_id"]: r for r in rows(ROOT / "research/results/T025/reviewed224.jsonl")}
    interaction = json.loads((ROOT / "research/results/T026/interaction_audit.json").read_text())
    cap_ids = set(interaction["t021_actual_mechanisms"]["cap_actually_removed_pages_discordant_cases"]["sample_ids"])
    groups = {key: [] for key in ("local_win", "local_loss", "both_correct", "both_wrong")}
    ineligible = []
    for source in cohort:
        sid = source["sample_id"]
        a, b = scores["sdp"][sid], scores["sd"][sid]
        group = "local_win" if a > b else "local_loss" if a < b else "both_correct" if a else "both_wrong"
        if not all(original[m][sid].get("candidates") for m in ("sd", "sdp")):
            ineligible.append(dict(sample_id=sid, stratum=group, reason="missing original first candidate exposure"))
            continue
        groups[group].append(dict(source, historical_stratum=group,
                                 old_primary_stage=reviews.get(sid, {}).get("primary_stage"),
                                 old_cap_removed_pages=sid in cap_ids))
    selected = []
    required_cap = []
    for group, quotas in QUOTAS.items():
        pool = sorted(groups[group], key=rank)
        # This coverage requirement is fixed before new outputs/scores and
        # consumes the existing stage quota, rather than adding handpicked wins.
        cap = next(c for c in pool if c["old_cap_removed_pages"] and c["old_primary_stage"] in quotas)
        required_cap.append(cap["sample_id"])
        for stage, count in quotas.items():
            chosen = [cap] if cap["old_primary_stage"] == stage else []
            chosen += [c for c in pool if c["old_primary_stage"] == stage and c["sample_id"] != cap["sample_id"]][:count-len(chosen)]
            assert len(chosen) == count
            selected += chosen
    for group in ("both_correct", "both_wrong"):
        selected += sorted(groups[group], key=rank)[:3]
    selected.sort(key=rank)
    assert len(selected) == len({c["sample_id"] for c in selected}) == 36
    repeated = {next(c["sample_id"] for c in selected if c["historical_stratum"] == group) for group in groups}
    caches = {"0": {}, "1": {}}
    output = []
    resources = {}
    actual_bindings = []
    pop = dict(local_win=130, local_loss=94, both_correct=534, both_wrong=333)
    sizes = dict(local_win=18, local_loss=12, both_correct=3, both_wrong=3)
    summary_dirs = {"0": str(ART / "SimpleDoc/outputs/qwen35_9b/summaries"),
                    "1": str(ART / "mmlb/qwen35_9b/summaries")}
    for source in selected:
        sid = source["sample_id"]
        public = {k: source["input"][k] for k in ("doc_id", "question")}
        key = hashlib.sha1((public["doc_id"] + "\n" + public["question"]).encode()).hexdigest()
        pages = {}
        for level, method in (("0", "sd"), ("1", "sdp")):
            old = original[method][sid]
            path = Path(old["trace_path"])
            assert sha(path) == old["trace_sha256"]
            trace = json.loads(path.read_text())
            event = next(e for e in trace["trace"] if e["event"] == "candidates")
            pages[level] = [int(p) for p in old["candidates"][0]["candidates"]]
            assert event["candidates"] == pages[level] and event["question_used"] == public["question"]
            value = dict(doc_id=public["doc_id"], question=public["question"], top_pages=pages[level])
            assert key not in caches[level] or caches[level][key] == value
            caches[level][key] = value
            actual_bindings.append(dict(sample_id=sid, method=method, trace_path=str(path),
                trace_sha256=old["trace_sha256"], candidate_pages=pages[level],
                candidate_source=event["candidate_source"], encoder_executed_in_T028=False))
            resources[str(path.resolve())] = sha(path)
            summary = Path(summary_dirs[level]) / (public["doc_id"] + ".json")
            resources[str(summary.resolve())] = sha(summary)
        pdf = ROOT / "data/MMLongBench/documents" / public["doc_id"]
        resources[str(pdf.resolve())] = sha(pdf)
        txt = ROOT / "data/MMLongBench/text_doc" / public["doc_id"].replace(".pdf", ".txt")
        if txt.exists():
            resources[str(txt.resolve())] = sha(txt)
        group = source["historical_stratum"]
        output.append(dict(sample_id=sid, dataset_index=source["dataset_index"], group=source["group"],
            input=public, analysis_input=source["input"], historical_stratum=group,
            historical_scores={m:scores[m][sid] for m in ("sd", "sdp")},
            population_weight=pop[group]/sizes[group], old_primary_stage=source["old_primary_stage"],
            old_cap_removed_pages=source["old_cap_removed_pages"], candidate_pages_by_level=pages,
            candidate_sets_differ=set(pages["0"]) != set(pages["1"]), selection_hash=rank(source),
            replicas=[1, 2] if sid in repeated else [1]))
    for level in ("0", "1"):
        path = OUT / ("official_actual_candidates.json" if level == "0" else "local_actual_candidates.json")
        save(path, dict(entries=caches[level], provenance="T021 actual first exposure; no T028 encoder execution"))
        resources[str(path.resolve())] = sha(path)
    (OUT / "cohort.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in output))
    save(OUT / "candidate_provenance.json", actual_bindings)
    config = dict(endpoint="http://127.0.0.1:8050/v1", model="docmemo-model", max_tokens=16384,
        seed_base=20261022, seed_stride=0, repeats=[1, 2], summary_dirs_by_level=summary_dirs,
        candidate_cache_paths_by_level={"0":str(OUT / "official_actual_candidates.json"),
                                        "1":str(OUT / "local_actual_candidates.json")},
        artifact_dir=str(ART / "T028"), max_physical_calls=512, new_judge_limit=320,
        max_new_judge_requests=320, max_iter=2, max_rounds=2, max_call_retries=1,
        native_thinking=False, context=131072, workers=4, single_gpu_seconds=7200,
        retrieval_prompt="prompts/page_retrieval_prompt.txt",
        judge=dict(model="gpt-6-luna", max_tokens=512, temperature=0, add_notanswerable=True),
        evaluator_sha256=sha(ROOT / "evaluation/evaluate_responses.py"))
    plan = dict(version="T028_quick36_full_factorial_v1", created_utc=datetime.now(timezone.utc).isoformat(),
        config=config, arms=[f"s{s}c{c}p{p}" for s in (0,1) for c in (0,1) for p in (0,1)],
        cases=output, cohort_sha256=sha(OUT / "cohort.jsonl"), smoke_ids=[c["sample_id"] for c in output[:2]],
        expected_jobs=320, stage_quotas=QUOTAS, historical_stratum_counts=dict(Counter(c["historical_stratum"] for c in output)),
        required_old_cap_coverage=required_cap, repeat_ids=sorted(repeated), ineligible=ineligible,
        sample_purpose="36 diagnostic cases, not 36 net-win cases or population confirmation",
        no_expansion=True, no_new_methods=True, no_formal_baseline_rerun=True,
        analysis=dict(primary="replica1 fixed36 unweighted diagnosis and original strata; full 7-term SD-anchored decomposition",
            exploratory_population_weighted=True, original36_net_is_not_cohort=True,
            bootstrap_repetitions=20000, bootstrap_seed=20261028,
            mechanism_cases="first6 answerable primary-replica score-discordant in frozen cohort order"))
    save(OUT / "plan.json", plan)
    for path in inputs + [OUT / "candidate_provenance.json", OUT / "cohort.jsonl"]:
        resources[str(path.resolve())] = sha(path)
    save(OUT / "resource_manifest.json", resources)
    print(json.dumps(dict(cases=36, jobs=320, smoke_ids=plan["smoke_ids"], repeat_ids=plan["repeat_ids"],
        differing_candidate_cases=sum(c["candidate_sets_differ"] for c in output),
        old_cap_cases=sum(c["old_cap_removed_pages"] for c in output), plan_sha256=sha(OUT / "plan.json"))))


def freeze():
    if (OUT / "freeze.json").exists():
        raise RuntimeError("Generation freeze already exists")
    sources = [ROOT / name for name in (
        "src/t028/runner.py", "src/t028/runtime.py", "src/t028/prepare.py", "src/t028/__init__.py",
        "src/t021/baselines.py", "src/t021/response.py", "src/t021/prepare.py", "src/t021_revision/response.py",
        "agent/retriever_agent.py", "agent/reasoning_agent.py", "pipeline/groupchat_controller.py",
        "modules/step02_page_retrieval.py", "modules/step03_target_page_qa.py", "utils/openai_helper.py",
        "prompts/page_retrieval_prompt.txt", "prompts/doc_qa_prompt.txt", "evaluation/evaluate_responses.py",
        "research/protocols/T028_quick36_attribution.md")]
    resources = json.loads((OUT / "resource_manifest.json").read_text())
    for name in ("research/results/T021/server.json", "research/results/T021/run_freeze.json",
                 "research/results/T023/grade_probes.json"):
        path = ROOT / name
        if path.exists(): resources[str(path.resolve())] = sha(path)
    save(OUT / "freeze.json", dict(version="T028_generation_freeze_v1", plan_sha256=sha(OUT / "plan.json"),
        cohort_sha256=sha(OUT / "cohort.jsonl"), sources={str(p):sha(p) for p in sources}, resources=resources,
        note="generation sources frozen before first call; grader/analyzer use separate later freeze before judging"))
    print(json.dumps(dict(frozen=True, plan_sha256=sha(OUT / "plan.json"), sources=len(sources), resources=len(resources))))


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("initialize", "freeze"))
    a = p.parse_args()
    (initialize if a.action == "initialize" else freeze)()
