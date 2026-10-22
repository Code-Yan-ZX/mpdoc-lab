"""Standing-judge grading and paired analysis for the frozen candidate-source swap.

Only extracted final answers enter the unchanged evaluator. Completed judge
responses can be replayed, but failed or unknown physical requests are never
silently sent again. Existing benchmark results remain read-only.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
from pathlib import Path
import random
import threading
from types import SimpleNamespace

from src.t021.judge import Journal, Wrapper, append, valid_judgment
from src.t021.judge import fingerprint as baseline_fingerprint

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T024"
EVALUATOR = ROOT / "evaluation/evaluate_responses.py"
EVALUATOR_SHA256 = "f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21"
ARMS = ("cached", "online")
JUDGE = dict(model="gpt-6-luna", max_tokens=512, temperature=0,
             add_notanswerable=True)
PROBE = ROOT / "research/results/T021/judge_probes.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def read_rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _hash_value(value):
    return value.get("sha256") if isinstance(value, dict) else value


def verify_plan(args):
    """Require a separately frozen plan hash, evaluator, source and cohort."""
    plan_hash = sha(args.plan)
    freeze_path = args.freeze or args.plan.parent / "freeze.json"
    frozen = json.loads(freeze_path.read_text()) if freeze_path.exists() else {}
    expected = args.expected_plan_sha256 or frozen.get("plan_sha256")
    if not expected or expected != plan_hash:
        raise ValueError("Missing or mismatched frozen plan hash")
    if sha(EVALUATOR) != EVALUATOR_SHA256:
        raise ValueError("Standing evaluator source changed")
    for group in ("sources", "source_sha256", "resources"):
        bindings = frozen.get(group, {})
        items = (bindings.items() if isinstance(bindings, dict) else
                 ((item["path"], item["sha256"]) for item in bindings))
        for path, expected_source in items:
            source = Path(path)
            if not source.is_absolute():
                source = ROOT / source
            if sha(source) != _hash_value(expected_source):
                raise ValueError(f"Frozen source changed: {source}")
    for item in read_rows(args.plan.parent / "baseline_snapshot.jsonl"):
        if sha(ROOT / item["path"]) != item["sha256"]:
            raise ValueError(f"Protected historical artifact changed: {item['path']}")
    snapshot_path = args.plan.parent / "baseline_snapshot.json"
    if snapshot_path.exists():
        for item in json.loads(snapshot_path.read_text()):
            source = Path(item["path"])
            source = source if source.is_absolute() else ROOT / source
            if sha(source) != item["sha256"]:
                raise ValueError(f"Protected historical artifact changed: {source}")
    plan = json.loads(args.plan.read_text())
    declared_judge = plan.get("config", {}).get("judge", plan.get("judge", {}))
    for key, value in JUDGE.items():
        if key in declared_judge and declared_judge[key] != value:
            raise ValueError(f"Frozen judge configuration differs: {key}")
    declared_evaluator = (plan.get("evaluator_sha256") or
                          plan.get("config", {}).get("evaluator_sha256") or
                          frozen.get("evaluator_sha256"))
    if declared_evaluator is not None and declared_evaluator != EVALUATOR_SHA256:
        raise ValueError("Frozen evaluator hash differs")
    cases = plan.get("cases", [])
    if not cases or len({r["sample_id"] for r in cases}) != len(cases):
        raise ValueError("Missing or duplicate planned cases")
    for case in cases:
        if not all(k in case.get("input", {}) for k in ("doc_id", "question", "answer")):
            raise ValueError("Frozen case lacks exact ground-truth identity")
    cohort = read_rows(args.cohort)
    if cohort and {r["sample_id"]: r for r in cohort} != {r["sample_id"]: r for r in cases}:
        raise ValueError("Cohort differs from frozen plan cases")
    return plan, plan_hash


def result_paths(args):
    if args.results:
        return [args.results]
    return [args.plan.parent / "arms" / arm / "results.jsonl" for arm in ARMS]


def indexed_results(args, cases, plan_hash):
    results = {}
    for path in result_paths(args):
        for row in read_rows(path):
            key = (row["sample_id"], row["arm"])
            if key in results or key[0] not in cases or key[1] not in ARMS:
                raise ValueError(f"Unknown or duplicate generation: {key}")
            if row.get("plan_sha256") != plan_hash:
                raise ValueError(f"Generation plan hash differs: {key}")
            case = cases[key[0]]
            if (row.get("input") != case["input"]
                    or row.get("candidate_pages") != case["candidate_pages_by_arm"][key[1]]):
                raise ValueError(f"Generation case or candidate-source identity differs: {key}")
            if not isinstance(row.get("predicted_answer"), str):
                raise ValueError(f"Prediction must be extracted text: {key}")
            if "final_answer" in row and row["final_answer"] != row["predicted_answer"]:
                raise ValueError(f"Final-answer aliases differ: {key}")
            if row.get("execution_status") not in ("success", "failed"):
                raise ValueError(f"Unknown execution status: {key}")
            if row["execution_status"] == "success" and not row["predicted_answer"].strip():
                raise ValueError(f"Empty answer cannot be successful: {key}")
            results[key] = row
    return results


def fingerprint(row, case):
    return digest(dict(sample_id=row["sample_id"], arm=row["arm"], input=case["input"],
                       predicted_answer=row["predicted_answer"],
                       execution_status=row["execution_status"],
                       plan_sha256=row["plan_sha256"],
                       trace_sha256=row.get("trace_sha256"),
                       request_ids=row.get("request_ids")))


def valid_raw(source, case, prediction):
    """Require raw evidence; execution-zero overlays can never be reused."""
    raw, sample = source.get("raw_result"), case["input"]
    return bool(isinstance(raw, dict) and valid_judgment(raw)
                and source.get("execution_status") == "success"
                and not source.get("execution_failure")
                and source.get("unresolved_judge") is False
                and not source.get("judge_truncated")
                and source.get("judge_model") == JUDGE["model"]
                and source.get("judge_max_tokens") == JUDGE["max_tokens"]
                and source.get("judge_temperature") == JUDGE["temperature"]
                and source.get("add_notanswerable") is True
                and source.get("evaluator_sha256") == EVALUATOR_SHA256
                and source.get("sample_id") == case["sample_id"]
                and source.get("predicted_answer") == prediction
                and source.get("score") == raw.get("score")
                and source.get("raw_judge_score") == raw.get("score")
                and raw.get("predicted_answer") == prediction
                and raw.get("doc_id") == sample["doc_id"]
                and raw.get("question") == sample["question"]
                and raw.get("ground_truth") == sample["answer"]
                and tuple(raw.get("evidence_pages", [])) == tuple(sample.get("evidence_pages", [])))


def prior_judgments(cases):
    found = {}
    frozen_cohort = {row["sample_id"]: row for row in
                     read_rows(ROOT / "research/results/T021/cohort.jsonl")}
    for method in ("sdp", "sd", "docmemo", "doclens"):
        path = ROOT / f"research/results/T021/revision_v2/formal/{method}/scores.jsonl"
        if not path.exists():
            continue
        result_path = path.with_name("results.jsonl")
        scores_hash, results_hash = sha(path), sha(result_path)
        originals = {r["sample_id"]: r for r in read_rows(result_path)}
        for line, source in enumerate(read_rows(path), 1):
            sid, prediction = source.get("sample_id"), source.get("predicted_answer")
            original = originals.get(sid)
            if (sid in cases and original is not None
                    and frozen_cohort.get(sid, {}).get("input") == cases[sid]["input"]
                    and original.get("predicted_answer") == prediction
                    and source.get("generation_fingerprint") == baseline_fingerprint(original, frozen_cohort[sid])
                    and valid_raw(source, cases[sid], prediction)):
                found.setdefault((sid, prediction), (source, dict(
                    kind="T021_v2_exact_same_case_answer", path=str(path), line=line,
                    file_sha256=scores_hash, raw_result_sha256=digest(source["raw_result"]),
                    results_path=str(result_path), results_sha256=results_hash,
                    generation_fingerprint=source["generation_fingerprint"])))
    # This pilot inherits T023's exact cohort; only same-case, same-final-answer
    # raw judgments can be reused. Neither prior generations nor their scores
    # substitute for the fresh T024 generation on either arm.
    from src.t023.grade import fingerprint as previous_fingerprint

    prior_dir = ROOT / "research/results/T023"
    prior_cohort = {r["sample_id"]: r for r in read_rows(prior_dir / "cohort.jsonl")}
    originals = {}
    original_paths = {}
    for arm in ("local", "official"):
        result_path = prior_dir / "arms" / arm / "results.jsonl"
        for original in read_rows(result_path):
            key = original["sample_id"], original["arm"]
            if key in originals:
                raise ValueError("Duplicate historical T023 generation")
            originals[key], original_paths[key] = original, result_path
    score_path = prior_dir / "judgments.jsonl"
    for line, source in enumerate(read_rows(score_path), 1):
        sid, prediction = source.get("sample_id"), source.get("predicted_answer")
        key = sid, source.get("arm")
        original = originals.get(key)
        old_case = prior_cohort.get(sid)
        if (sid in cases and original is not None and old_case is not None
                and old_case["input"] == cases[sid]["input"]
                and original.get("input") == cases[sid]["input"]
                and original.get("predicted_answer") == prediction
                and source.get("generation_fingerprint") == previous_fingerprint(original, old_case)
                and valid_raw(source, cases[sid], prediction)):
            result_path = original_paths[key]
            found.setdefault((sid, prediction), (source, dict(
                kind="T023_exact_same_case_answer", path=str(score_path), line=line,
                file_sha256=sha(score_path), raw_result_sha256=digest(source["raw_result"]),
                results_path=str(result_path), results_sha256=sha(result_path),
                generation_fingerprint=source["generation_fingerprint"])))
    return found


def _object(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: _object(v) for k, v in value.items()})
    if isinstance(value, list):
        return [_object(v) for v in value]
    return value


class ReplayWrapper:
    def __init__(self, start, end):
        self.start, self.end, self.truncated = start, end, False

    def create(self, **kwargs):
        if digest(kwargs) != digest(self.start["payload"]):
            raise ValueError("Journal replay payload differs")
        if not self.end.get("success"):
            raise RuntimeError("Recorded judge transport failed; no automatic retry")
        response = _object(self.end["response"])
        self.truncated = response.choices[0].finish_reason == "length"
        return response


class CappedJournal(Journal):
    def __init__(self, path, limit):
        super().__init__(path)
        self.limit, self.reserved = limit, self.count
        starts = [r for r in self.events if r["event"] == "request_start"]
        if len({r["label"] for r in starts}) != len(starts):
            raise ValueError("Duplicate judge request labels")
        if len({r["request_id"] for r in starts}) != len(starts):
            raise ValueError("Duplicate judge request IDs")

    def request(self, client, label, kwargs):
        with self.lock:
            if self.reserved >= self.limit:
                raise RuntimeError("Frozen physical judge request budget exhausted")
            self.reserved += 1
        return super().request(client, label, kwargs)


def _budget(plan):
    budgets = plan.get("budgets", plan.get("config", {}).get("budgets", {}))
    return min(160, int(budgets.get("max_judge_requests", budgets.get("judge_requests", 160))))


def verified_probe():
    """Reuse the completed standing-judge checks without another API request."""
    probe = json.loads(PROBE.read_text())
    expected = dict(model=JUDGE["model"], max_tokens=512, temperature=0,
                    evaluator_sha256=EVALUATOR_SHA256, passed=9, total=9)
    if any(probe.get(k) != v for k, v in expected.items()):
        raise ValueError("Prior standing-judge probe is incompatible or failed")
    rows = probe.get("results", [])
    if len(rows) != 9 or any(not r.get("valid") or not valid_judgment(r)
                             or r.get("score") != r.get("expected") for r in rows):
        raise ValueError("Prior standing-judge probe lacks nine valid results")
    return dict(path=str(PROBE), sha256=sha(PROBE), passed=9, total=9,
                new_physical_requests=0)


def grade(args):
    from evaluation.evaluate_responses import normalize_pages, process_item
    plan, plan_hash = verify_plan(args)
    cases = {r["sample_id"]: r for r in plan["cases"]}
    results = indexed_results(args, cases, plan_hash)
    selected = [sid for sid in cases if not args.sample_ids or sid in args.sample_ids]
    if args.sample_ids and set(args.sample_ids) - cases.keys():
        raise ValueError("Unknown requested case")
    expected = {(sid, arm) for sid in selected for arm in ARMS}
    if not expected <= results.keys():
        raise ValueError(f"Generation incomplete: {sorted(expected - results.keys())}")
    exact = {(c["input"]["doc_id"], c["input"]["question"],
              normalize_pages(c["input"].get("evidence_pages", []))): c["input"]
             for c in cases.values()}
    by_question = defaultdict(list)
    for case in cases.values():
        sample = case["input"]
        by_question[sample["doc_id"], sample["question"]].append(sample)
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.RLock()
    with args.scores.with_suffix(".lock").open("a") as process_lock:
        fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = CappedJournal(args.judge_requests, _budget(plan))
        manifest = dict(version="T024_judge_v1", plan_path=str(args.plan.resolve()),
                        plan_sha256=plan_hash, evaluator_sha256=EVALUATOR_SHA256,
                        judge=JUDGE, max_physical_judge_requests=_budget(plan),
                        automatic_retries=0, reused_quality_probe=verified_probe())
        manifest_path = args.plan.parent / "grading_manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Existing grading manifest differs")
        save(manifest_path, manifest)
        latest = {}
        for score in read_rows(args.scores):
            key = (score["sample_id"], score["arm"])
            if key in latest or key not in results:
                raise ValueError(f"Duplicate or unknown saved judgment: {key}")
            if (score["plan_sha256"] != plan_hash or score["evaluator_sha256"] != EVALUATOR_SHA256
                    or score["generation_fingerprint"] != fingerprint(results[key], cases[key[0]])):
                raise ValueError(f"Saved judgment identity changed: {key}")
            latest[key] = score
        old = prior_judgments(cases)
        for key, score in latest.items():
            if valid_raw(score, cases[key[0]], score["predicted_answer"]):
                old.setdefault((key[0], score["predicted_answer"]), (score, dict(
                    kind="T024_existing_same_case_answer", path=str(args.scores.resolve()),
                    generation_fingerprint=score["generation_fingerprint"])))
        groups = defaultdict(list)
        for key in sorted(expected - latest.keys()):
            row = results[key]
            groups[key[0], row["predicted_answer"], row["execution_status"]].append(key)
        starts = {r["label"]: r for r in journal.events if r["event"] == "request_start"}
        ends = {r["request_id"]: r for r in journal.events if r["event"] == "request_end"}
        labels = {group: f"T024:{plan_hash}:{group[0]}:{digest(dict(prediction=group[1]))}"
                  for group in groups}
        needed = sum(status == "success" and (sid, prediction) not in old and labels[group] not in starts
                     for group in groups for sid, prediction, status in [group])
        if journal.count + needed > journal.limit:
            raise ValueError("Remaining unique answers exceed physical judge budget")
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
                sample = cases[sid]["input"]
                raw = process_item(dict(input=sample, final_answer=prediction,
                                        processed_response=prediction), wrapper, JUDGE["model"],
                                   exact, by_question, 512, 0., True)
                truncated = wrapper.truncated
                valid = bool(valid_judgment(raw) and not truncated
                             and raw.get("doc_id") == sample["doc_id"]
                             and raw.get("question") == sample["question"]
                             and raw.get("ground_truth") == sample["answer"]
                             and raw.get("predicted_answer") == prediction
                             and tuple(raw.get("evidence_pages", [])) == tuple(sample.get("evidence_pages", [])))
            for key in groups[group]:
                row, case = results[key], cases[sid]
                append(args.scores, dict(
                    sample_id=sid, arm=key[1], predicted_answer=prediction,
                    execution_status=status, generation_fingerprint=fingerprint(row, case),
                    input_sha256=digest(case["input"]), plan_sha256=plan_hash,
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
    return dict(new_score_rows=sum(map(len, groups.values())), unique_new_requests=needed,
                plan_sha256=plan_hash, automatic_retries=0)


def exact_mcnemar(wins, losses):
    n = wins + losses
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n) if n else 1.


def percentile(values, p):
    position = (len(values) - 1) * p
    lo, hi = math.floor(position), math.ceil(position)
    return values[lo] + (values[hi] - values[lo]) * (position - lo)


def paired(ids, cases, first, second, repetitions, seed):
    known = [sid for sid in ids if first.get(sid) in (0, 1) and second.get(sid) in (0, 1)]
    wins = [sid for sid in known if first[sid] > second[sid]]
    losses = [sid for sid in known if first[sid] < second[sid]]
    n, complete = len(ids), len(known) == len(ids)
    lower = sum((first.get(s) if first.get(s) in (0, 1) else 0) -
                (second.get(s) if second.get(s) in (0, 1) else 1) for s in ids)
    upper = sum((first.get(s) if first.get(s) in (0, 1) else 1) -
                (second.get(s) if second.get(s) in (0, 1) else 0) for s in ids)
    ci = None
    if complete and n:
        by_doc = defaultdict(list)
        for sid in ids:
            by_doc[cases[sid]["input"]["doc_id"]].append(first[sid] - second[sid])
        clusters = [(sum(v), len(v)) for v in by_doc.values()]
        rng, draws = random.Random(seed), []
        for _ in range(repetitions):
            chosen = [clusters[rng.randrange(len(clusters))] for _ in clusters]
            draws.append(sum(c[0] for c in chosen) / sum(c[1] for c in chosen))
        draws.sort()
        ci = [percentile(draws, .025), percentile(draws, .975)]
    return dict(expected_n=n, complete_pairs=len(known), complete=complete,
                wins=len(wins), losses=len(losses), ties=len(known)-len(wins)-len(losses),
                win_ids=wins, loss_ids=losses, delta=(len(wins)-len(losses))/n if complete and n else None,
                delta_bounds=[lower/n, upper/n] if n else None,
                exact_mcnemar_p=exact_mcnemar(len(wins), len(losses)) if complete and n else None,
                document_cluster_bootstrap95=ci,
                document_clusters=len({cases[s]["input"]["doc_id"] for s in ids}),
                bootstrap_repetitions=repetitions, bootstrap_seed=seed)


def accuracy(ids, values):
    known = [values.get(s) for s in ids if values.get(s) in (0, 1)]
    n, correct = len(ids), sum(known)
    return dict(expected_n=n, resolved_n=len(known), correct=correct,
                unresolved_ids=[s for s in ids if values.get(s) not in (0, 1)],
                accuracy=correct/n if n and len(known) == n else None,
                accuracy_bounds=[correct/n, (correct+n-len(known))/n] if n else None)


def cost_summary(args):
    result = dict(generation={})
    for arm in ARMS:
        path = args.plan.parent / "arms" / arm / "requests.jsonl"
        rows = read_rows(path)
        starts = {r["request_id"]: r for r in rows if r.get("event") in ("start", "request_start")}
        ends = {r["request_id"]: r for r in rows if r.get("event") in ("end", "request_end")}
        usage = [r["usage"] for r in ends.values() if isinstance(r.get("usage"), dict)]
        result["generation"][arm] = dict(
            path=str(path), physical_requests=len(starts), completed_requests=len(ends),
            unknown_request_ids=sorted(set(starts)-set(ends)), usage_known_requests=len(usage),
            usage_unknown_requests=len(starts)-len(usage),
            prompt_tokens=sum(u.get("prompt_tokens", 0) or 0 for u in usage),
            completion_tokens=sum(u.get("completion_tokens", 0) or 0 for u in usage),
            image_exposures=sum((r.get("image_count", len(r.get("images", []))) or 0) *
                                (r.get("n", 1) or 1) for r in starts.values()),
            http_seconds=sum(r.get("elapsed_seconds", r.get("seconds", 0)) or 0 for r in ends.values()))
        result["generation"][arm]["by_stage"] = {
            stage: dict(physical_requests=sum(row.get("stage") == stage for row in starts.values()),
                        prompt_tokens=sum((row.get("usage") or {}).get("prompt_tokens", 0) or 0
                                          for row in ends.values() if row.get("stage") == stage),
                        completion_tokens=sum((row.get("usage") or {}).get("completion_tokens", 0) or 0
                                              for row in ends.values() if row.get("stage") == stage))
            for stage in ("retrieval", "qa")}
    rows = read_rows(args.judge_requests)
    starts = {r["request_id"]: r for r in rows if r.get("event") == "request_start"}
    ends = {r["request_id"]: r for r in rows if r.get("event") == "request_end"}
    usage = [(r.get("response") or {}).get("usage") for r in ends.values()]
    known = [u for u in usage if isinstance(u, dict)]
    result["judge"] = dict(physical_requests=len(starts), completed_requests=len(ends),
                            unknown_request_ids=sorted(set(starts)-set(ends)),
                            transport_failures=sum(not r.get("success") for r in ends.values()),
                            usage_unknown_requests=len(starts)-len(known),
                            prompt_tokens=sum(u.get("prompt_tokens", 0) or 0 for u in known),
                            completion_tokens=sum(u.get("completion_tokens", 0) or 0 for u in known),
                            http_seconds=sum(r.get("seconds", 0) or 0 for r in ends.values()))
    candidate_path = args.plan.parent / "candidate_provenance.jsonl"
    candidate_rows = read_rows(candidate_path)
    sessions = read_rows(args.plan.parent / "online_sessions.jsonl")
    result["candidate_preparation"] = dict(
        path=str(candidate_path), rows=len(candidate_rows),
        measured_seconds={field: sum(row[field] for row in candidate_rows
                                    if isinstance(row.get(field), (int, float)))
                          for field in sorted({key for row in candidate_rows for key in row
                                               if key.endswith("_seconds")})},
        measured_stage_seconds={field: sum(row.get("timing", {}).get(field, 0)
                                          for row in candidate_rows)
                                for field in sorted({key for row in candidate_rows
                                                     for key in row.get("timing", {})
                                                     if key.endswith("_seconds")})},
        original_measurements=candidate_rows,
        sessions=sessions,
        measured_process_seconds={field: sum(row.get(field, 0) for row in sessions)
                                  for field in ("model_load_wall_seconds", "cache_read_wall_seconds",
                                                "process_wall_seconds")},
        interpretation="Lookup, official encoder and scoring costs are measured separately from downstream LLM requests; no equal-realized-cost claim.")
    discarded_path = args.plan.parent / "preflight_mpdoc" / "candidate_provenance.jsonl"
    discarded = read_rows(discarded_path)
    discarded_sessions = read_rows(discarded_path.with_name("online_sessions.jsonl"))
    result["discarded_preflight_candidate_preparation"] = dict(
        path=str(discarded_path), rows=len(discarded),
        excluded_from_formal_candidate_comparison=True,
        reason="The mpdoc package environment differs from frozen T021 SD; these candidates were superseded before any downstream LLM generation.",
        measured_seconds={field: sum(row.get(field, 0) for row in discarded)
                          for field in ("wall_seconds", "cpu_seconds")},
        measured_stage_seconds={field: sum(row.get("timing", {}).get(field, 0) for row in discarded)
                                for field in sorted({key for row in discarded
                                                     for key in row.get("timing", {})
                                                     if key.endswith("_seconds")})},
        measured_process_seconds={field: sum(row.get(field, 0) for row in discarded_sessions)
                                  for field in ("model_load_wall_seconds", "cache_read_wall_seconds",
                                                "process_wall_seconds")},
        sessions=discarded_sessions,
        downstream_llm_requests=0)
    result["all_actual_candidate_frontend_queries"] = len(candidate_rows) + len(discarded)
    result["notes"] = ["Tokens are measured usage; equal output caps do not imply equal realized costs.",
                        "Request time is a sum, not GPU service wall time or dollar cost.",
                        "Existing fixed baseline generation and judgments were not rerun."]
    return result


def analyze(args):
    plan, plan_hash = verify_plan(args)
    cases = {r["sample_id"]: r for r in plan["cases"]}
    results = indexed_results(args, cases, plan_hash)
    values, sources, seen = {arm: {} for arm in ARMS}, Counter(), set()
    for score in read_rows(args.scores):
        key = (score["sample_id"], score["arm"])
        if key in seen or key not in results:
            raise ValueError(f"Duplicate or unknown judgment: {key}")
        seen.add(key)
        if (score["plan_sha256"] != plan_hash or score["evaluator_sha256"] != EVALUATOR_SHA256
                or score["generation_fingerprint"] != fingerprint(results[key], cases[key[0]])):
            raise ValueError(f"Judgment is not bound to generation: {key}")
        if score.get("execution_failure"):
            if results[key]["execution_status"] != "failed" or score.get("score") != 0:
                raise ValueError("Invalid execution-failure overlay")
            values[key[1]][key[0]] = 0
        elif not score.get("unresolved_judge"):
            if not valid_raw(score, cases[key[0]], results[key]["predicted_answer"]):
                raise ValueError(f"Reported score lacks valid raw judgment: {key}")
            values[key[1]][key[0]] = score["score"]
        sources[score["judgment_source"]["kind"]] += 1
    ids = list(cases)
    groups = dict(all=ids,
                  answerable=[s for s in ids if cases[s]["input"]["answer"] != "Not answerable"],
                  NA=[s for s in ids if cases[s]["input"]["answer"] == "Not answerable"])
    for group in sorted({c.get("group", "unspecified") for c in cases.values()}):
        groups[f"cohort_{group}"] = [s for s in ids if cases[s].get("group", "unspecified") == group]
    selection = dict(paired_generation_n=0, same_page_order_ids=[], same_page_set_ids=[],
                     different_page_set_ids=[], missing_pair_ids=[],
                     same_candidate_order_ids=[], same_candidate_set_ids=[],
                     different_candidate_set_ids=[])
    for sid in ids:
        if any((sid, a) not in results for a in ARMS):
            selection["missing_pair_ids"].append(sid)
            continue
        selection["paired_generation_n"] += 1
        cached_candidates, online_candidates = [cases[sid]["candidate_pages_by_arm"][a]
                                                for a in ARMS]
        if cached_candidates == online_candidates:
            selection["same_candidate_order_ids"].append(sid)
        (selection["same_candidate_set_ids"] if set(cached_candidates) == set(online_candidates)
         else selection["different_candidate_set_ids"]).append(sid)
        cached, online = [results[sid, a].get("pages_for_qa", []) for a in ARMS]
        if cached == online:
            selection["same_page_order_ids"].append(sid)
        (selection["same_page_set_ids"] if set(cached) == set(online) else
         selection["different_page_set_ids"]).append(sid)
    groups["same_selected_page_set"] = selection["same_page_set_ids"]
    groups["different_selected_page_set"] = selection["different_page_set_ids"]
    groups["same_candidate_set"] = selection["same_candidate_set_ids"]
    groups["different_candidate_set"] = selection["different_candidate_set_ids"]
    fixed = {}
    for method in ("sd", "sdp", "docmemo", "doclens"):
        old = {s: cases[s].get("baseline_scores", {}).get(method) for s in ids}
        if all(v is None for v in old.values()):
            continue
        fixed[method] = dict(groups={k: accuracy(v, old) for k, v in groups.items()},
                             cached_minus_fixed_descriptive=paired(ids, cases, values["cached"], old,
                                                                 args.bootstrap, args.seed),
                             online_minus_fixed_descriptive=paired(ids, cases, values["online"], old,
                                                                    args.bootstrap, args.seed))
    output = dict(version="T024_candidate_swap_statistics_v1", plan_sha256=plan_hash,
                  evaluator_sha256=EVALUATOR_SHA256,
                  methods={a: dict(groups={k: accuracy(v, values[a]) for k, v in groups.items()},
                                   execution_failure_ids=[s for s in ids if (s, a) in results
                                                          and results[s, a]["execution_status"] == "failed"])
                           for a in ARMS},
                  primary_cached_minus_online={k: paired(v, cases, values["cached"], values["online"],
                                                          args.bootstrap, args.seed) for k, v in groups.items()},
                  selection=selection, fixed_baselines_descriptive_only=fixed,
                  score_sources=dict(sources), costs=cost_summary(args),
                  inputs={str(p): sha(p) if p.exists() else None
                          for p in [args.plan, args.cohort, args.scores, args.judge_requests] + result_paths(args)},
                  notes=["Primary contrast is cached candidates minus official online retrieval candidates.",
                         "Page-summary resources, executable navigation/QA code and budget caps are held fixed; selected QA pages may mediate candidate-source effects.",
                         "Execution failures retain the planned denominator as zero; unresolved judges remain unknown.",
                         "Subgroups and selection-conditioned contrasts are descriptive, not independent confirmation tests.",
                         "Official online candidates use the frozen T021 SD CPU float32 adaptation; historical cache generation used CUDA bfloat16, so this contrast does not isolate cache storage from encoder precision/device.",
                         "Fixed-baseline scores are historical descriptive reuse and do not isolate candidate-source effects.",
                         "Document bootstrap resamples whole documents and retains all within-document case pairs.",
                         "A small paired pilot cannot by itself attribute the entire historical full-benchmark advantage."])
    save(args.output, output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("grade", "analyze"):
        p = sub.add_parser(name)
        p.add_argument("--plan", type=Path, default=OUT / "plan.json")
        p.add_argument("--freeze", type=Path)
        p.add_argument("--expected-plan-sha256")
        p.add_argument("--cohort", type=Path, default=OUT / "cohort.jsonl")
        p.add_argument("--results", type=Path, help="Optional merged results; default reads both arm files")
        p.add_argument("--scores", type=Path, default=OUT / "judgments.jsonl")
        p.add_argument("--judge-requests", type=Path, default=OUT / "judge_requests.jsonl")
        if name == "grade":
            p.add_argument("--model", choices=[JUDGE["model"]], required=True)
            p.add_argument("--add_notanswerable", action="store_true", required=True)
            p.add_argument("--sample-ids", nargs="+")
            p.add_argument("--workers", type=int, default=12)
            p.add_argument("--base-url", default="https://llm-api.net/v1")
            p.add_argument("--api-key-file", type=Path, default=Path("/home/yzx/doct/artifacts/secrets/gpt6luna_key"))
        else:
            p.add_argument("--output", type=Path, default=OUT / "metrics.json")
            p.add_argument("--bootstrap", type=int, default=20000)
            p.add_argument("--seed", type=int, default=20261024)
    args = parser.parse_args()
    if getattr(args, "workers", 1) <= 0 or getattr(args, "bootstrap", 1) <= 0:
        parser.error("workers/bootstrap must be positive")
    output = grade(args) if args.command == "grade" else analyze(args)
    print(json.dumps(output if args.command == "grade" else output["primary_cached_minus_online"]["all"],
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
