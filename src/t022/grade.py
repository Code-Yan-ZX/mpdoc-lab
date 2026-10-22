"""Grade the frozen T022 pilot and report separate development/confirmation pairs.

The evaluator and judge transport are reused unchanged. A completed physical
request can be replayed from its journal after a crash; an unknown or failed
request is never resent automatically. This module does not generate answers.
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
from typing import Any

from src.t021.judge import (Journal, Wrapper, append, valid_judgment,
                            fingerprint as baseline_fingerprint)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T022/pilot"
EVALUATOR = ROOT / "evaluation/evaluate_responses.py"
EVALUATOR_SHA256 = "f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21"
ARMS = ("ordinary", "fact_first")
JUDGE = dict(model="gpt-6-luna", max_tokens=512, temperature=0,
             add_notanswerable=True)


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def read_rows(path: Path) -> list[dict]:
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def save(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _hash_value(value):
    return value.get("sha256") if isinstance(value, dict) else value


def verify_plan(args) -> tuple[dict, str]:
    """Require an independent expected plan hash before grading or analysis."""
    plan_path = args.plan.resolve()
    plan_hash = sha(plan_path)
    freeze_path = args.freeze or plan_path.parent / "freeze.json"
    frozen = json.loads(freeze_path.read_text()) if freeze_path.exists() else {}
    expected = args.expected_plan_sha256 or frozen.get("plan_sha256")
    if expected is None:
        files = frozen.get("files", {})
        for key in (str(plan_path), str(plan_path.relative_to(ROOT))
                    if plan_path.is_relative_to(ROOT) else str(plan_path), "plan.json"):
            if key in files:
                expected = _hash_value(files[key])
                break
    manifest_path = plan_path.parent / "grading_manifest.json"
    if expected is None and manifest_path.exists():
        expected = json.loads(manifest_path.read_text())["plan_sha256"]
    if not expected or expected != plan_hash:
        raise ValueError("Missing or mismatched frozen plan hash; supply --expected-plan-sha256")
    if sha(EVALUATOR) != EVALUATOR_SHA256:
        raise ValueError("Standing evaluator source changed")
    bindings = []
    for key in ("sources", "source_sha256"):
        declared_sources = frozen.get(key, {})
        if isinstance(declared_sources, dict):
            bindings.extend((path, _hash_value(value)) for path, value in declared_sources.items())
        elif isinstance(declared_sources, list):
            bindings.extend((item["path"], item["sha256"]) for item in declared_sources)
    for path, expected_source in bindings:
        source_path = Path(path)
        if not source_path.is_absolute():
            source_path = ROOT / source_path
        if sha(source_path) != expected_source:
            raise ValueError(f"Frozen pilot source changed: {source_path}")
    plan = json.loads(plan_path.read_text())
    declared_eval = (plan.get("evaluator_sha256") or
                     plan.get("config", {}).get("evaluator_sha256") or
                     frozen.get("evaluator_sha256") or
                     _hash_value(frozen.get("files", {}).get("evaluation/evaluate_responses.py")))
    if declared_eval is not None and declared_eval != EVALUATOR_SHA256:
        raise ValueError("Plan/freeze evaluator hash differs from standing evaluator")
    declared_judge = plan.get("config", {}).get("judge")
    if isinstance(declared_judge, dict):
        for key, value in JUDGE.items():
            if key in declared_judge and declared_judge[key] != value:
                raise ValueError(f"Unexpected frozen judge {key}")
    cases = plan.get("cases", [])
    if not cases or len({row["sample_id"] for row in cases}) != len(cases):
        raise ValueError("Missing or duplicate planned cases")
    for case in cases:
        sample = case.get("input", {})
        if case.get("split") not in ("dev", "confirm"):
            raise ValueError("Each case must belong to dev or confirm")
        if not all(key in sample for key in ("doc_id", "question", "answer")):
            raise ValueError("Frozen case lacks exact ground-truth identity")
        if type(case.get("baseline_score")) not in (int, float) or case["baseline_score"] not in (0, 1):
            raise ValueError("Frozen baseline score must be resolved binary")
    return plan, plan_hash


def fingerprint(row: dict, case: dict) -> str:
    return digest(dict(sample_id=row["sample_id"], arm=row["arm"], split=row["split"],
                       input=case["input"], predicted_answer=row["predicted_answer"],
                       execution_status=row["execution_status"]))


def indexed_results(path: Path, cases: dict, plan_hash: str) -> dict:
    result = {}
    for row in read_rows(path):
        key = (row["sample_id"], row["arm"])
        if key in result or key[0] not in cases or key[1] not in ARMS:
            raise ValueError(f"Unknown or duplicate pilot generation {key}")
        if row.get("split") != cases[key[0]]["split"]:
            raise ValueError(f"Split changed: {key}")
        if row.get("plan_sha256", plan_hash) != plan_hash:
            raise ValueError(f"Result plan hash mismatch: {key}")
        if not isinstance(row.get("predicted_answer"), str):
            raise ValueError(f"Prediction must be extracted text: {key}")
        if row.get("execution_status") not in ("success", "failed"):
            raise ValueError(f"Unexpected execution status: {key}")
        if row["execution_status"] == "success" and not row["predicted_answer"].strip():
            raise ValueError(f"Empty answer cannot be successful execution: {key}")
        result[key] = row
    return result


def valid_raw(source: dict, case: dict, prediction: str) -> bool:
    """Never interpret an execution-zero overlay as an old raw judgment."""
    raw = source.get("raw_result")
    sample = case["input"]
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


def prior_judgments(cases: dict) -> dict:
    found = {}
    frozen_cohort = {row["sample_id"]: row for row in
                     read_rows(ROOT / "research/results/T021/cohort.jsonl")}
    for method in ("sdp", "sd", "docmemo", "doclens"):
        path = ROOT / f"research/results/T021/revision_v2/formal/{method}/scores.jsonl"
        if not path.exists():
            continue
        file_hash = sha(path)
        result_path = path.with_name("results.jsonl")
        original_results = {row["sample_id"]: row for row in read_rows(result_path)}
        for line, source in enumerate(read_rows(path), 1):
            sid = source.get("sample_id")
            if sid not in cases:
                continue
            prediction = source.get("predicted_answer")
            original = original_results.get(sid)
            if (original is not None and frozen_cohort.get(sid, {}).get("input") == cases[sid]["input"]
                    and original.get("predicted_answer") == prediction
                    and source.get("generation_fingerprint") == baseline_fingerprint(original, frozen_cohort[sid])
                    and valid_raw(source, cases[sid], prediction)):
                found.setdefault((sid, prediction), (source, dict(
                    kind="T021_v2_exact_same_case_answer", path=str(path), line=line,
                    file_sha256=file_hash, raw_result_sha256=digest(source["raw_result"]),
                    results_path=str(result_path), results_sha256=sha(result_path),
                    generation_fingerprint=source["generation_fingerprint"])))
    return found


def _object(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: _object(item) for key, item in value.items()})
    if isinstance(value, list):
        return [_object(item) for item in value]
    return value


class ReplayWrapper:
    """Re-enter unchanged process_item using a completed, hash-bound response."""
    def __init__(self, start, end):
        self.start, self.end, self.truncated = start, end, False

    def create(self, **kwargs):
        if digest(kwargs) != digest(self.start["payload"]):
            raise ValueError("Journal replay judge payload mismatch")
        if not self.end.get("success"):
            raise RuntimeError("Recorded judge transport failed; no automatic retry")
        response = _object(self.end["response"])
        self.truncated = response.choices[0].finish_reason == "length"
        return response


class CappedJournal(Journal):
    def __init__(self, path, limit):
        super().__init__(path)
        self.limit = limit
        self.reserved = self.count

    def request(self, client, label, kwargs):
        with self.lock:
            if self.reserved >= self.limit:
                raise RuntimeError("Frozen physical judge request budget exhausted")
            self.reserved += 1
        return super().request(client, label, kwargs)


def _budget(plan):
    budgets = plan.get("budgets", plan.get("config", {}).get("budgets", {}))
    return min(72, int(budgets.get("max_judge_requests", budgets.get("judge_requests", 72))))


def grade(args):
    from evaluation.evaluate_responses import process_item, normalize_pages
    plan, plan_hash = verify_plan(args)
    cases = {row["sample_id"]: row for row in plan["cases"]}
    results = indexed_results(args.results, cases, plan_hash)
    selected = {sid: case for sid, case in cases.items()
                if args.split == "all" or case["split"] == args.split}
    expected = {(sid, arm) for sid in selected for arm in ARMS}
    if not expected <= results.keys():
        raise ValueError(f"Generation is incomplete for requested split: {sorted(expected - results.keys())}")
    exact = {(case["input"]["doc_id"], case["input"]["question"],
              normalize_pages(case["input"].get("evidence_pages", []))): case["input"]
             for case in cases.values()}
    by_question = defaultdict(list)
    for case in cases.values():
        sample = case["input"]
        by_question[(sample["doc_id"], sample["question"])].append(sample)
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.RLock()
    with args.scores.with_suffix(".lock").open("a") as process_lock:
        fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        journal = CappedJournal(args.judge_requests, _budget(plan))
        manifest = dict(version="T022_judge_v1", plan_path=str(args.plan.resolve()),
                        plan_sha256=plan_hash, evaluator_sha256=EVALUATOR_SHA256,
                        judge=JUDGE, max_physical_judge_requests=_budget(plan),
                        automatic_retries=0)
        manifest_path = args.plan.parent / "grading_manifest.json"
        if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
            raise ValueError("Existing grading manifest differs")
        save(manifest_path, manifest)
        latest = {}
        for score in read_rows(args.scores):
            key = (score["sample_id"], score["arm"])
            if key in latest or key not in results:
                raise ValueError(f"Duplicate or unknown score: {key}")
            if (score["plan_sha256"] != plan_hash or
                    score["evaluator_sha256"] != EVALUATOR_SHA256 or
                    score["generation_fingerprint"] != fingerprint(results[key], cases[key[0]])):
                raise ValueError(f"Saved judgment identity changed: {key}")
            latest[key] = score
        old = prior_judgments(cases)
        for key, score in latest.items():
            if valid_raw(score, cases[key[0]], score["predicted_answer"]):
                old.setdefault((key[0], score["predicted_answer"]), (score, dict(
                    kind="T022_existing_same_case_answer", path=str(args.scores.resolve()),
                    generation_fingerprint=score["generation_fingerprint"])))
        groups = defaultdict(list)
        for key in sorted(expected):
            if key not in latest:
                row = results[key]
                groups[(key[0], row["predicted_answer"], row["execution_status"])].append(key)
        starts = {row["label"]: row for row in journal.events if row["event"] == "request_start"}
        ends = {row["request_id"]: row for row in journal.events if row["event"] == "request_end"}
        labels = {}
        physical_needed = 0
        for group, keys in groups.items():
            sid, prediction, status = group
            label = f"T022:{plan_hash}:{sid}:{digest(dict(prediction=prediction))}"
            labels[group] = label
            if status == "success" and (sid, prediction) not in old and label not in starts:
                physical_needed += 1
        if journal.count + physical_needed > journal.limit:
            raise ValueError("Remaining unique answers exceed frozen physical judge budget")
        # A client is constructed only when a new physical request is required.
        client = None
        if physical_needed:
            import httpx
            from openai import OpenAI
            client = OpenAI(api_key=args.api_key_file.read_text().strip(), base_url=args.base_url,
                            max_retries=0, timeout=120,
                            http_client=httpx.Client(trust_env=False, follow_redirects=False))

        def work(group):
            sid, prediction, status = group
            raw, truncated, source, request_id = None, False, {}, None
            failure = status == "failed"
            if failure:
                source = dict(kind="execution_failure_zero", physical_request=False)
                valid = True
            elif (sid, prediction) in old:
                previous, source = old[(sid, prediction)]
                raw, valid = previous["raw_result"], True
            else:
                label = labels[group]
                if label in starts:
                    start = starts[label]
                    request_id = start["request_id"]
                    wrapper = ReplayWrapper(start, ends[request_id])
                    source = dict(kind="completed_journal_replay", request_id=request_id,
                                  path=str(args.judge_requests.resolve()))
                else:
                    wrapper = Wrapper(client, journal, label)
                    source = dict(kind="new_judge", label=label,
                                  path=str(args.judge_requests.resolve()))
                sample = cases[sid]["input"]
                raw = process_item(dict(input=sample, final_answer=prediction,
                                        processed_response=prediction), wrapper, JUDGE["model"],
                                   exact, by_question, JUDGE["max_tokens"], 0., True)
                truncated = wrapper.truncated
                valid = bool(valid_judgment(raw) and not truncated and
                             raw.get("doc_id") == sample["doc_id"] and
                             raw.get("question") == sample["question"] and
                             raw.get("ground_truth") == sample["answer"] and
                             raw.get("predicted_answer") == prediction)
            for key in groups[group]:
                row, case = results[key], cases[sid]
                record = dict(sample_id=sid, split=case["split"], arm=key[1],
                              predicted_answer=prediction, execution_status=status,
                              group=case.get("group"), baseline_score=case["baseline_score"],
                              generation_fingerprint=fingerprint(row, case),
                              input_sha256=digest(case["input"]), plan_sha256=plan_hash,
                              evaluator_sha256=EVALUATOR_SHA256,
                              score=0 if failure else raw["score"] if valid else None,
                              raw_judge_score=raw.get("score") if raw else None,
                              raw_result=raw, execution_failure=failure,
                              unresolved_judge=not valid, judge_truncated=truncated,
                              judge_model=JUDGE["model"], judge_max_tokens=512,
                              judge_temperature=0, add_notanswerable=True,
                              judgment_source=source, automatic_retry=False,
                              utc=datetime.now(timezone.utc).isoformat())
                append(args.scores, record, lock)
            return dict(sample_id=sid, aliases=len(groups[group]), source=source["kind"],
                        unresolved=not valid)
        try:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for future in as_completed([pool.submit(work, group) for group in groups]):
                    print(json.dumps(future.result()), flush=True)
        finally:
            if client is not None:
                client.close()
    return dict(new_score_rows=sum(map(len, groups.values())), unique_new_requests=physical_needed,
                plan_sha256=plan_hash, automatic_retries=0)


def exact_mcnemar(wins, losses):
    n = wins + losses
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n) if n else 1.


def percentile(values, p):
    position = (len(values) - 1) * p
    low, high = math.floor(position), math.ceil(position)
    return values[low] + (values[high] - values[low]) * (position - low)


def paired(ids, cases, first, second, repetitions, seed):
    known = [sid for sid in ids if first.get(sid) in (0, 1) and second.get(sid) in (0, 1)]
    wins = [sid for sid in known if first[sid] > second[sid]]
    losses = [sid for sid in known if first[sid] < second[sid]]
    complete = len(known) == len(ids)
    n = len(ids)
    lower = sum((first.get(sid) if first.get(sid) in (0, 1) else 0) -
                (second.get(sid) if second.get(sid) in (0, 1) else 1) for sid in ids)
    upper = sum((first.get(sid) if first.get(sid) in (0, 1) else 1) -
                (second.get(sid) if second.get(sid) in (0, 1) else 0) for sid in ids)
    ci = None
    if complete and n:
        by_doc = defaultdict(list)
        for sid in ids:
            by_doc[cases[sid]["input"]["doc_id"]].append(first[sid] - second[sid])
        clusters = [(sum(values), len(values)) for values in by_doc.values()]
        rng, samples = random.Random(seed), []
        for _ in range(repetitions):
            chosen = [clusters[rng.randrange(len(clusters))] for _ in clusters]
            samples.append(sum(c[0] for c in chosen) / sum(c[1] for c in chosen))
        samples.sort()
        ci = [percentile(samples, .025), percentile(samples, .975)]
    return dict(expected_n=n, complete_pairs=len(known), complete=complete,
                wins=len(wins), losses=len(losses), ties=len(known)-len(wins)-len(losses),
                win_ids=wins, loss_ids=losses,
                delta=(len(wins)-len(losses))/n if complete and n else None,
                delta_bounds=[lower/n, upper/n] if n else None,
                exact_mcnemar_p=exact_mcnemar(len(wins), len(losses)) if complete and n else None,
                document_cluster_bootstrap95=ci,
                document_clusters=len({cases[sid]["input"]["doc_id"] for sid in ids}),
                bootstrap_repetitions=repetitions, bootstrap_seed=seed)


def accuracy(ids, values):
    known = [values.get(sid) for sid in ids if values.get(sid) in (0, 1)]
    n, correct = len(ids), sum(known)
    return dict(expected_n=n, resolved_n=len(known), correct=correct,
                unresolved_ids=[sid for sid in ids if values.get(sid) not in (0, 1)],
                accuracy=correct/n if n and len(known) == n else None,
                accuracy_bounds=[correct/n, (correct+n-len(known))/n] if n else None)


def cost_summary(args, results):
    generation = read_rows(args.requests)
    judge = read_rows(args.judge_requests)
    summary = dict(generation={}, judge={})
    for split in ("dev", "confirm"):
        summary["generation"][split] = {}
        for arm in ARMS:
            starts = {r["request_id"]: r for r in generation
                      if r.get("event") in ("start", "request_start")
                      and r.get("split") == split and r.get("arm") == arm}
            ends = {r["request_id"]: r for r in generation
                    if r.get("event") in ("end", "request_end") and r["request_id"] in starts}
            complete = [r for r in ends.values() if isinstance(r.get("usage"), dict)]
            matching = [r for r in results.values() if r["split"] == split and r["arm"] == arm]
            summary["generation"][split][arm] = dict(
                physical_requests=len(starts), completed_requests=len(ends),
                unknown_request_ids=sorted(set(starts)-set(ends)),
                usage_known_requests=len(complete), usage_unknown_requests=len(starts)-len(complete),
                prompt_tokens=sum(r["usage"].get("prompt_tokens", 0) or 0 for r in complete),
                completion_tokens=sum(r["usage"].get("completion_tokens", 0) or 0 for r in complete),
                http_seconds=sum(r.get("elapsed_seconds", r.get("seconds", 0)) or 0 for r in ends.values()),
                reading_pages=sum(r.get("reading_pages", 0) or 0 for r in matching),
                image_exposures=sum(r.get("image_exposures", 0) or 0 for r in matching),
                result_rows=len(matching))
    starts = {r["request_id"]: r for r in judge if r.get("event") == "request_start"}
    ends = {r["request_id"]: r for r in judge if r.get("event") == "request_end"}
    usage = [(r.get("response") or {}).get("usage") for r in ends.values()]
    known = [u for u in usage if isinstance(u, dict)]
    summary["judge"] = dict(physical_requests=len(starts), completed_requests=len(ends),
                            unknown_request_ids=sorted(set(starts)-set(ends)),
                            transport_failures=sum(not r.get("success") for r in ends.values()),
                            usage_unknown_requests=len(starts)-len(known),
                            prompt_tokens=sum(u.get("prompt_tokens", 0) or 0 for u in known),
                            completion_tokens=sum(u.get("completion_tokens", 0) or 0 for u in known),
                            http_seconds=sum(r.get("seconds", 0) or 0 for r in ends.values()))
    split_by_sid = {row["sample_id"]: row["split"] for row in results.values()}
    split_ids = defaultdict(set)
    for request_id, start in starts.items():
        label = start.get("label", "").split(":")
        sid = label[2] if len(label) >= 4 and label[0] == "T022" else None
        split_ids[split_by_sid.get(sid, "unknown")].add(request_id)
    summary["judge"]["by_split"] = {}
    for split, request_ids in split_ids.items():
        completed = [ends[rid] for rid in request_ids if rid in ends]
        measured = [(row.get("response") or {}).get("usage") for row in completed]
        known_usage = [usage for usage in measured if isinstance(usage, dict)]
        summary["judge"]["by_split"][split] = dict(
            physical_requests=len(request_ids), completed_requests=len(completed),
            usage_unknown_requests=len(request_ids)-len(known_usage),
            prompt_tokens=sum(u.get("prompt_tokens", 0) or 0 for u in known_usage),
            completion_tokens=sum(u.get("completion_tokens", 0) or 0 for u in known_usage),
            http_seconds=sum(row.get("seconds", 0) or 0 for row in completed))
    summary["notes"] = ["Tokens are measured usage, not output caps; unknown usage is retained.",
                         "Summed request time is not GPU service wall time or dollar cost.",
                         "Frozen baseline generation/judgment costs are not incurred again."]
    return summary


def analyze(args):
    plan, plan_hash = verify_plan(args)
    cases = {r["sample_id"]: r for r in plan["cases"]}
    results = indexed_results(args.results, cases, plan_hash)
    values, score_sources = {arm: {} for arm in ARMS}, Counter()
    seen = set()
    for score in read_rows(args.scores):
        key = (score["sample_id"], score["arm"])
        if key in seen or key not in results:
            raise ValueError(f"Duplicate or unknown judgment: {key}")
        seen.add(key)
        if (score["plan_sha256"] != plan_hash or score["evaluator_sha256"] != EVALUATOR_SHA256
                or score["generation_fingerprint"] != fingerprint(results[key], cases[key[0]])):
            raise ValueError(f"Judgment is not bound to current result: {key}")
        if score.get("execution_failure"):
            if results[key]["execution_status"] != "failed" or score.get("score") != 0:
                raise ValueError("Invalid execution failure overlay")
            values[key[1]][key[0]] = 0
        elif not score.get("unresolved_judge"):
            if not valid_raw(score, cases[key[0]], results[key]["predicted_answer"]):
                raise ValueError(f"Reported score lacks a valid bound raw judgment: {key}")
            if score["score"] != score["raw_result"]["score"]:
                raise ValueError("Report score differs from raw judgment")
            values[key[1]][key[0]] = score["score"]
        score_sources[score["judgment_source"]["kind"]] += 1
    splits = {}
    for split in ("dev", "confirm"):
        ids = [sid for sid, case in cases.items() if case["split"] == split]
        subgroups = dict(all=ids,
                        answerable=[sid for sid in ids if cases[sid]["input"]["answer"] != "Not answerable"],
                        NA=[sid for sid in ids if cases[sid]["input"]["answer"] == "Not answerable"],
                        baseline_correct=[sid for sid in ids if cases[sid]["baseline_score"] == 1],
                        baseline_wrong=[sid for sid in ids if cases[sid]["baseline_score"] == 0])
        baseline = {sid: cases[sid]["baseline_score"] for sid in ids}
        methods = {}
        for arm in ARMS:
            methods[arm] = dict(groups={name: accuracy(members, values[arm])
                                       for name, members in subgroups.items()},
                                execution_failure_ids=[sid for sid in ids if (sid, arm) in results
                                                       and results[sid, arm]["execution_status"] == "failed"],
                                baseline_correct_regression_ids=[sid for sid in subgroups["baseline_correct"]
                                                                 if values[arm].get(sid) == 0],
                                versus_fixed_baseline_descriptive=paired(
                                    ids, cases, values[arm], baseline, args.bootstrap, args.seed))
        splits[split] = dict(methods=methods, primary_fact_first_minus_ordinary={
            name: paired(members, cases, values["fact_first"], values["ordinary"],
                         args.bootstrap, args.seed) for name, members in subgroups.items()})
    output = dict(version="T022_pilot_statistics_v1", plan_sha256=plan_hash,
                  evaluator_sha256=EVALUATOR_SHA256, splits=splits,
                  score_sources=dict(score_sources), costs=cost_summary(args, results),
                  inputs={str(p): sha(p) if p.exists() else None
                          for p in (args.plan, args.results, args.scores, args.requests, args.judge_requests)},
                  notes=["Development and confirmation are reported separately; development is not confirmation.",
                         "Primary paired comparison uses the same new pages and two-call budget per arm.",
                         "Unresolved judge outcomes remain unknown; headline accuracy/tests are withheld until complete.",
                         "Generation execution failures are zero with the planned denominator retained.",
                         "Fixed-baseline comparisons are descriptive reuse, not reruns under the pilot budget.",
                         "Cluster bootstrap resamples whole documents, retaining all case pairs within each sampled document."])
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
        p.add_argument("--results", type=Path, default=OUT / "results.jsonl")
        p.add_argument("--scores", type=Path, default=OUT / "scores.jsonl")
        p.add_argument("--requests", type=Path, default=OUT / "requests.jsonl")
        p.add_argument("--judge-requests", type=Path, default=OUT / "judge_requests.jsonl")
        if name == "grade":
            p.add_argument("--model", choices=[JUDGE["model"]], required=True)
            p.add_argument("--add_notanswerable", action="store_true", required=True)
            p.add_argument("--split", choices=["dev", "confirm", "all"], default="all")
            p.add_argument("--workers", type=int, default=12)
            p.add_argument("--base-url", default="https://llm-api.net/v1")
            p.add_argument("--api-key-file", type=Path,
                           default=Path("/home/yzx/doct/artifacts/secrets/gpt6luna_key"))
        else:
            p.add_argument("--output", type=Path, default=OUT / "analysis.json")
            p.add_argument("--bootstrap", type=int, default=20000)
            p.add_argument("--seed", type=int, default=20261022)
    args = parser.parse_args()
    if getattr(args, "workers", 1) <= 0 or getattr(args, "bootstrap", 1) <= 0:
        parser.error("workers/bootstrap must be positive")
    result = grade(args) if args.command == "grade" else analyze(args)
    if args.command == "grade":
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(json.dumps({split: data["primary_fact_first_minus_ordinary"]["all"]
                          for split, data in result["splits"].items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
