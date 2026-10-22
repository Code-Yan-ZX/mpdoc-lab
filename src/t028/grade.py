"""Grade frozen factorial diagnostic answers; default check never calls an API.

The standing evaluator and judge contract are unchanged. A judgment may be
shared only by the same frozen case, ground truth and exact final-answer text.
Unknown physical requests stop resumption; failed requests are not retried.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import threading

from src.t021.judge import Wrapper, append, valid_judgment
from src.t024.grade import (CappedJournal, EVALUATOR, EVALUATOR_SHA256, JUDGE,
                           ReplayWrapper, ROOT, digest, save, sha,
                           valid_raw, verified_probe)

OUT = ROOT / "research/results/T028"
ARMS = tuple(f"s{s}c{c}p{p}" for s in (0, 1) for c in (0, 1) for p in (0, 1))


def read_rows(path):
    """Never parse a partially appended JSONL record during generation."""
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise RuntimeError(f"JSONL append in flight; read-only recheck required: {path}")
    return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]


def analysis_case(case):
    return {**case, "input": case.get("analysis_input", case["input"])}


def load_plan(args):
    plan_path = Path(args.plan)
    plan = json.loads(plan_path.read_text())
    freeze_path = Path(getattr(args, "freeze", None) or plan_path.parent / "freeze.json")
    freeze = json.loads(freeze_path.read_text())
    plan_hash = sha(plan_path)
    if plan_hash != freeze.get("plan_sha256"):
        raise ValueError("Missing or changed frozen plan hash")
    if sha(EVALUATOR) != EVALUATOR_SHA256:
        raise ValueError("Standing evaluator changed")
    for name in ("sources", "source_sha256", "resources"):
        bindings = freeze.get(name, {})
        if isinstance(bindings, dict):
            entries = bindings.items()
        else:
            entries = ((r["path"], r["sha256"]) for r in bindings)
        for path, expected in entries:
            source = Path(path)
            source = source if source.is_absolute() else ROOT / source
            expected = expected.get("sha256") if isinstance(expected, dict) else expected
            if sha(source) != expected:
                raise ValueError(f"Frozen source/resource changed: {source}")
    cohort_path = Path(getattr(args, "cohort", None) or plan_path.parent / "cohort.jsonl")
    cohort = read_rows(cohort_path)
    rows = plan.get("cases")
    if not isinstance(rows, list):
        rows = cohort
    if not rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate frozen case identities")
    if cohort and cohort != rows:
        raise ValueError("Frozen plan and cohort differ")
    expected_cohort_hash = plan.get("cohort_sha256", freeze.get("cohort_sha256"))
    if expected_cohort_hash and sha(cohort_path) != expected_cohort_hash:
        raise ValueError("Frozen cohort hash differs")
    for case in rows:
        public, private = case["input"], analysis_case(case)["input"]
        if not all(k in private for k in ("doc_id", "question", "answer", "evidence_pages")):
            raise ValueError("Missing exact analysis ground truth")
        if any(public[k] != private[k] for k in ("doc_id", "question")):
            raise ValueError("Public and analysis case identity differ")
        replicas = case.get("replicas", [1])
        if not replicas or len(set(replicas)) != len(replicas) or any(r not in (1, 2) for r in replicas):
            raise ValueError("Invalid planned replicas")
    configured = plan.get("config", {}).get("judge", plan.get("judge", {}))
    if any(k in configured and configured[k] != v for k, v in JUDGE.items()):
        raise ValueError("Judge contract differs")
    evaluator = plan.get("config", {}).get("evaluator_sha256", plan.get("evaluator_sha256"))
    if evaluator and evaluator != EVALUATOR_SHA256:
        raise ValueError("Plan evaluator hash differs")
    if plan.get("arms") != list(ARMS):
        raise ValueError("Frozen factorial arms differ")
    if plan.get("expected_jobs") != sum(len(c.get("replicas", [1])) * len(ARMS) for c in rows):
        raise ValueError("Frozen expected logical job count differs")
    grading_freeze = plan_path.parent / "grading_freeze.json"
    if grading_freeze.exists():
        bound = json.loads(grading_freeze.read_text())
        if bound.get("plan_sha256") != plan_hash:
            raise ValueError("Grading freeze plan differs")
        for source, expected in bound.get("sources", {}).items():
            source = Path(source)
            source = source if source.is_absolute() else ROOT / source
            if sha(source) != expected:
                raise ValueError(f"Frozen grading/analysis source changed: {source}")
    return plan, plan_hash, {r["sample_id"]: r for r in rows}


def planned_keys(cases):
    return {(sid, replica, arm) for sid, c in cases.items()
            for replica in c.get("replicas", [1]) for arm in ARMS}


def result_paths(args, cases):
    if getattr(args, "results", None):
        return [Path(args.results)]
    parent = Path(args.plan).parent
    flat = parent / "results.jsonl"
    if flat.exists():
        return [flat]
    replicas = sorted({r for c in cases.values() for r in c.get("replicas", [1])})
    return [parent / "arms" / f"r{r}" / arm / "results.jsonl" for r in replicas for arm in ARMS]


def indexed_results(args, cases, plan_hash):
    found, expected = {}, planned_keys(cases)
    for path in result_paths(args, cases):
        for row in read_rows(path):
            key = row["sample_id"], row["replica"], row["arm"]
            if key not in expected or key in found:
                raise ValueError(f"Unknown or duplicate result: {key}")
            if row.get("plan_sha256") != plan_hash or row.get("input") != cases[key[0]]["input"]:
                raise ValueError(f"Generation binding differs: {key}")
            if row.get("execution_status") not in ("success", "failed"):
                raise ValueError(f"Unknown execution status: {key}")
            if not isinstance(row.get("predicted_answer"), str):
                raise ValueError(f"Final answer must be extracted text: {key}")
            if row["execution_status"] == "success" and not row["predicted_answer"].strip():
                raise ValueError(f"Empty successful answer: {key}")
            trace = row.get("trace_path")
            if trace and row.get("trace_sha256") and sha(trace) != row["trace_sha256"]:
                raise ValueError(f"Generation trace changed: {key}")
            found[key] = row
    return found


def fingerprint(row, case):
    return digest(dict(sample_id=row["sample_id"], replica=row["replica"], arm=row["arm"],
                       input=case["input"], analysis_input=analysis_case(case)["input"],
                       predicted_answer=row["predicted_answer"],
                       execution_status=row["execution_status"], plan_sha256=row["plan_sha256"],
                       trace_sha256=row.get("trace_sha256"),
                       logical_physical_bindings=row.get("logical_physical_bindings")))


def prior_judgments(cases):
    from src.t024.grade import prior_judgments as earlier, fingerprint as old_fingerprint
    compatible = {sid: analysis_case(c) for sid, c in cases.items()}
    found = earlier(compatible)
    directory = ROOT / "research/results/T024"
    old_cases = {r["sample_id"]: r for r in read_rows(directory / "cohort.jsonl")}
    originals, paths = {}, {}
    for arm in ("cached", "online"):
        path = directory / "arms" / arm / "results.jsonl"
        for row in read_rows(path):
            key = row["sample_id"], row["arm"]
            if key in originals:
                raise ValueError("Duplicate old T024 result")
            originals[key], paths[key] = row, path
    score_path = directory / "judgments.jsonl"
    hashes = {}
    for line, source in enumerate(read_rows(score_path), 1):
        sid, prediction = source.get("sample_id"), source.get("predicted_answer")
        key = sid, source.get("arm")
        original, old_case = originals.get(key), old_cases.get(sid)
        if (sid not in compatible or original is None or old_case is None
                or old_case["input"] != compatible[sid]["input"]
                or original.get("predicted_answer") != prediction
                or source.get("generation_fingerprint") != old_fingerprint(original, old_case)
                or not valid_raw(source, compatible[sid], prediction)):
            continue
        path = paths[key]
        for bound in (score_path, path):
            if str(bound) not in hashes:
                hashes[str(bound)] = sha(bound)
        found.setdefault((sid, prediction), (source, dict(
            kind="T024_exact_same_case_answer", path=str(score_path), line=line,
            file_sha256=hashes[str(score_path)], results_path=str(path),
            results_sha256=hashes[str(path)], raw_result_sha256=digest(source["raw_result"]),
            generation_fingerprint=source["generation_fingerprint"])))
    return found


def indexed_scores(args, cases, results, plan_hash):
    scores = {}
    for score in read_rows(args.scores):
        key = score["sample_id"], score["replica"], score["arm"]
        if key in scores or key not in results:
            raise ValueError(f"Unknown or duplicate judgment: {key}")
        if (score.get("plan_sha256") != plan_hash
                or score.get("evaluator_sha256") != EVALUATOR_SHA256
                or score.get("generation_fingerprint") != fingerprint(results[key], cases[key[0]])):
            raise ValueError(f"Judgment binding differs: {key}")
        if score.get("execution_failure"):
            if (results[key]["execution_status"] != "failed" or score.get("score") != 0
                    or score.get("unresolved_judge") is not False or score.get("raw_result") is not None):
                raise ValueError(f"Invalid execution-zero judgment: {key}")
        elif not score.get("unresolved_judge"):
            if not valid_raw(score, analysis_case(cases[key[0]]), results[key]["predicted_answer"]):
                raise ValueError(f"Invalid raw judgment: {key}")
        elif score.get("score") is not None:
            raise ValueError(f"Unresolved judge must not receive a binary score: {key}")
        scores[key] = score
    return scores


def judge_limit(plan):
    value = plan.get("config", {}).get("new_judge_limit")
    if value is None:
        value = plan.get("budgets", {}).get("new_judge_limit")
    if value is None or type(value) is not int or value < 1:
        raise ValueError("Missing positive frozen new_judge_limit")
    return value


def grade(args, allow_api=False):
    from evaluation.evaluate_responses import normalize_pages, process_item
    plan, plan_hash, cases = load_plan(args)
    results = indexed_results(args, cases, plan_hash)
    selected = set(args.sample_ids or cases)
    if selected - cases.keys():
        raise ValueError("Unknown requested case")
    replicas = set(getattr(args, "replicas", None) or (1, 2))
    if replicas - {1, 2}:
        raise ValueError("Unknown requested replica")
    expected = {k for k in planned_keys(cases) if k[0] in selected and k[1] in replicas}
    if expected - results.keys():
        raise ValueError(f"Generation incomplete: {len(expected - results.keys())} missing logical results")
    grading_freeze = args.plan.parent / "grading_freeze.json"
    if allow_api and not grading_freeze.exists():
        raise ValueError("Real judging requires a separately frozen grading source manifest")
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.RLock()
    with args.scores.with_suffix(".lock").open("a") as process_lock:
        fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = CappedJournal(args.judge_requests, judge_limit(plan))
        saved = indexed_scores(args, cases, results, plan_hash)
        old = prior_judgments(cases)
        for key, score in saved.items():
            if valid_raw(score, analysis_case(cases[key[0]]), score["predicted_answer"]):
                old.setdefault((key[0], score["predicted_answer"]), (score, dict(
                    kind="T028_existing_same_case_answer", path=str(args.scores.resolve()),
                    generation_fingerprint=score["generation_fingerprint"],
                    raw_result_sha256=digest(score["raw_result"]))))
        groups = defaultdict(list)
        for key in sorted(expected - saved.keys()):
            row = results[key]
            groups[key[0], row["predicted_answer"], row["execution_status"]].append(key)
        starts = {r["label"]: r for r in journal.events if r["event"] == "request_start"}
        ends = {r["request_id"]: r for r in journal.events if r["event"] == "request_end"}
        labels = {g: f"T028:{plan_hash}:{g[0]}:{digest(dict(prediction=g[1]))}" for g in groups}
        needed = sum(status == "success" and (sid, pred) not in old and labels[g] not in starts
                     for g in groups for sid, pred, status in [g])
        if journal.count + needed > journal.limit:
            raise ValueError("Remaining unique answers exceed frozen physical judge budget")
        summary = dict(plan_sha256=plan_hash, expected_logical_results=len(expected),
                       available_logical_results=len(results), saved_judgments=len(saved),
                       new_score_rows=sum(map(len, groups.values())), new_unique_requests_needed=needed,
                       existing_physical_requests=journal.count, physical_request_limit=journal.limit,
                       automatic_retries=0, api_allowed=allow_api,
                       reused_quality_probe=verified_probe())
        if not allow_api:
            return summary
        manifest = dict(version="T028_judge_v1", plan_path=str(args.plan.resolve()),
                        plan_sha256=plan_hash, evaluator_sha256=EVALUATOR_SHA256, judge=JUDGE,
                        grading_freeze_sha256=sha(grading_freeze),
                        max_physical_judge_requests=journal.limit, automatic_retries=0,
                        reused_quality_probe=summary["reused_quality_probe"],
                        reuse_policy="same sample_id, exact GT identity, exact answer text, valid raw judgment only")
        path = args.plan.parent / "grading_manifest.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Existing grading manifest differs")
        save(path, manifest)
        exact, by_question = {}, defaultdict(list)
        for c in cases.values():
            sample = analysis_case(c)["input"]
            key = sample["doc_id"], sample["question"], normalize_pages(sample["evidence_pages"])
            if key in exact and exact[key] != sample:
                raise ValueError("Ambiguous exact ground truth")
            exact[key] = sample
            by_question[sample["doc_id"], sample["question"]].append(sample)
        client = None
        if needed:
            import httpx
            from openai import OpenAI
            client = OpenAI(api_key=args.api_key_file.read_text().strip(), base_url=args.base_url,
                            max_retries=0, timeout=120,
                            http_client=httpx.Client(trust_env=False, follow_redirects=False))

        def work(group):
            sid, prediction, status = group
            raw, truncated, failure = None, False, status == "failed"
            if failure:
                source, valid = dict(kind="execution_failure_zero", physical_request=False), True
            elif (sid, prediction) in old:
                previous, source = old[sid, prediction]
                raw, valid = previous["raw_result"], True
            else:
                label = labels[group]
                if label in starts:
                    start = starts[label]
                    wrapper = ReplayWrapper(start, ends[start["request_id"]])
                    source = dict(kind="completed_journal_replay", request_id=start["request_id"],
                                  path=str(args.judge_requests.resolve()))
                else:
                    wrapper = Wrapper(client, journal, label)
                    source = dict(kind="new_judge", label=label, path=str(args.judge_requests.resolve()))
                sample = analysis_case(cases[sid])["input"]
                raw = process_item(dict(input=sample, final_answer=prediction, processed_response=prediction),
                                   wrapper, JUDGE["model"], exact, by_question, 512, 0., True)
                truncated = wrapper.truncated
                candidate = dict(raw_result=raw, execution_status="success", execution_failure=False,
                                 unresolved_judge=False, judge_truncated=truncated,
                                 judge_model=JUDGE["model"], judge_max_tokens=512, judge_temperature=0,
                                 add_notanswerable=True, evaluator_sha256=EVALUATOR_SHA256,
                                 sample_id=sid, predicted_answer=prediction,
                                 score=raw.get("score") if raw else None,
                                 raw_judge_score=raw.get("score") if raw else None)
                valid = valid_raw(candidate, analysis_case(cases[sid]), prediction)
            for key in groups[group]:
                row, case = results[key], cases[sid]
                append(args.scores, dict(
                    sample_id=sid, replica=key[1], arm=key[2], predicted_answer=prediction,
                    execution_status=status, generation_fingerprint=fingerprint(row, case),
                    input_sha256=digest(analysis_case(case)["input"]), plan_sha256=plan_hash,
                    evaluator_sha256=EVALUATOR_SHA256,
                    score=0 if failure else raw["score"] if valid else None,
                    raw_judge_score=raw.get("score") if raw else None, raw_result=raw,
                    execution_failure=failure, unresolved_judge=not valid, judge_truncated=truncated,
                    judge_model=JUDGE["model"], judge_max_tokens=512, judge_temperature=0,
                    add_notanswerable=True, judgment_source=source, automatic_retry=False,
                    utc=datetime.now(timezone.utc).isoformat()), lock)
            return dict(sample_id=sid, aliases=len(groups[group]), source=source["kind"], unresolved=not valid)

        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for future in as_completed([pool.submit(work, group) for group in groups]):
                    print(json.dumps(future.result(), ensure_ascii=False), flush=True)
        finally:
            if client is not None:
                client.close()
        return summary


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", nargs="?", choices=("check", "grade"), default="check")
    p.add_argument("--plan", type=Path, default=OUT / "plan.json")
    p.add_argument("--freeze", type=Path)
    p.add_argument("--cohort", type=Path)
    p.add_argument("--results", type=Path)
    p.add_argument("--scores", type=Path, default=OUT / "judgments.jsonl")
    p.add_argument("--judge-requests", type=Path, default=OUT / "judge_requests.jsonl")
    p.add_argument("--sample-ids", nargs="*")
    p.add_argument("--replicas", nargs="+", type=int)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--base-url", default="https://llm-api.net/v1")
    p.add_argument("--api-key-file", type=Path, default=Path("/home/yzx/doct/artifacts/secrets/gpt6luna_key"))
    return p


def main():
    args = parser().parse_args()
    if args.workers < 1:
        raise ValueError("workers must be positive")
    print(json.dumps(grade(args, allow_api=args.mode == "grade"), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
