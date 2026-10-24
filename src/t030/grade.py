"""T030 standing-judge grading. Default check is read-only and never calls API.

Exact case/answer aliases share one judgment. Unknown, failed, truncated, or
invalid physical requests are never automatically retried. The original
evaluator and T021 probe/journal implementations remain unchanged.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import json
import logging
from pathlib import Path
import threading
from types import SimpleNamespace

from src.t021.judge import Journal, Wrapper, append, fingerprint as old_fingerprint, run_probes, valid_judgment
from .core import OUT, ROOT, digest, rows, save, sha
from .runtime import verify_freeze

ARMS = tuple(f"{condition}:{mode}" for condition in ("ordinary_data", "intervention_data")
             for mode in ("rewrite", "patch"))
JUDGE = {"model": "gpt-6-luna", "max_tokens": 512, "temperature": 0, "add_notanswerable": True}
EVALUATOR = ROOT / "evaluation/evaluate_responses.py"


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise ValueError(f"Incomplete JSONL: {path}")
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def contract():
    return dict(JUDGE, evaluator_sha256=sha(EVALUATOR))


def identity(case):
    return {key: case[key] for key in ("case_id", "sample_id", "source_run", "source_method", "pdf_sha256")} | {
        "original_input": case["evaluation_only"]["original_input"],
        "method_input_sha256": case["method_input_sha256"],
    }


def answer_key(case, prediction):
    return digest({"identity": identity(case), "prediction": prediction, "judge": contract()})


def raw_matches(raw, case, prediction):
    from evaluation.evaluate_responses import normalize_pages
    original = case["evaluation_only"]["original_input"]
    return (valid_judgment(raw) and raw.get("doc_id") == original["doc_id"]
            and raw.get("question") == original["question"]
            and raw.get("ground_truth") == original["answer"]
            and raw.get("predicted_answer") == prediction
            and normalize_pages(raw.get("evidence_pages")) == normalize_pages(original["evidence_pages"])
            and raw.get("is_notanswerable_gt") == (original["answer"] == "Not answerable"))


def historical_score(case):
    """Require a full original-input binding, not just question text equality."""
    old = case["evaluation_only"]["baseline_score_record"]
    original = case["evaluation_only"]["original_input"]
    prediction = case["method_input"]["predicted_answer"]
    expected = {"judge_model": JUDGE["model"], "judge_max_tokens": 512, "judge_temperature": 0,
                "add_notanswerable": True, "evaluator_sha256": sha(EVALUATOR),
                "unresolved_judge": False, "judge_truncated": False, "execution_failure": False,
                "execution_status": "success", "sample_id": case["sample_id"], "predicted_answer": prediction}
    if any(old.get(k) != v for k, v in expected.items()):
        raise ValueError(f"Historical judge contract differs: {case['case_id']}")
    if old.get("method", old.get("arm")) != case["source_method"]:
        raise ValueError("Historical source method differs")
    if case["source_run"] == "T021_revision_v2":
        expected_fp = old_fingerprint(old, {"input_sha256": digest(original)})
        bound = old.get("generation_fingerprint") == expected_fp
    else:
        bound = old.get("input_sha256") == digest(original)
    if not bound or not raw_matches(old.get("raw_result"), case, prediction):
        raise ValueError(f"Historical full identity/raw judgment differs: {case['case_id']}")
    if old["score"] != old["raw_result"]["score"] or old["score"] != case["evaluation_only"]["baseline_score"]:
        raise ValueError("Historical binary score differs")
    return old


def load_cases(path=OUT / "case_candidates.jsonl"):
    cases = read_jsonl(path)
    found = {}
    for case in cases:
        cid = case["case_id"]
        original = case["evaluation_only"]["original_input"]
        if cid in found or cid != case["sample_id"] + ":" + case["source_method"]:
            raise ValueError("Duplicate or inconsistent case identity")
        if digest(case["method_input"]) != case["method_input_sha256"]:
            raise ValueError("Public input hash differs")
        if any(case["method_input"][k] != original[k] for k in ("doc_id", "question")):
            raise ValueError("Public/reference identity differs")
        historical_score(case)
        found[cid] = case
    return found


def result_index(path, cases):
    result = {}
    supplied = read_jsonl(path)
    drafts = {r["case_id"]: r for r in read_jsonl(OUT / "drafts.jsonl")} if supplied else {}
    current_freeze = sha(OUT / "freeze.json")
    for row in supplied:
        key = row["case_id"], row["arm"]
        case = cases.get(key[0])
        if not case or key in result or key[1] not in ARMS:
            raise ValueError(f"Unknown/duplicate result: {key}")
        if row.get("sample_id") != case["sample_id"] or row.get("split") != case["split"]:
            raise ValueError(f"Result identity differs: {key}")
        if row.get("method_input_sha256") != case["method_input_sha256"]:
            raise ValueError(f"Result input differs: {key}")
        if row.get("freeze_sha256") != current_freeze:
            raise ValueError(f"Result belongs to a different generation freeze: {key}")
        draft = drafts.get(key[0])
        if not draft or row.get("draft_sha256") != digest(draft["records"]):
            raise ValueError(f"Result is not bound to the common current draft: {key}")
        if row.get("condition") + ":" + row.get("mode") != key[1]:
            raise ValueError("Result condition/mode differs from arm")
        if not isinstance(row.get("predicted_answer"), str) or row.get("execution_status") != "success":
            raise ValueError(f"Expected final extracted answer/fallback, not an unresolved execution: {key}")
        result[key] = row
    return result


def validate_score(record, case, result):
    if record.get("case_id") != case["case_id"] or record.get("arm") != result["arm"]:
        raise ValueError("Score case/arm differs")
    if record.get("result_sha256") != digest(result) or record.get("identity_sha256") != digest(identity(case)):
        raise ValueError("Score generation/full identity binding differs")
    if record.get("judge_contract") != contract() or record.get("answer_key") != answer_key(case, result["predicted_answer"]):
        raise ValueError("Score standing-judge contract differs")
    if record.get("predicted_answer") != result["predicted_answer"]:
        raise ValueError("Scored final answer differs")
    if record.get("unresolved_judge") is True:
        if record.get("score") is not None:
            raise ValueError("Unresolved judgment must not have a binary score")
    elif record.get("unresolved_judge") is not False or record.get("judge_truncated") is not False or not raw_matches(record.get("raw_result"), case, result["predicted_answer"]):
        raise ValueError("Invalid resolved score")
    elif record.get("score") != record["raw_result"]["score"]:
        raise ValueError("Final score differs from raw judge")


def score_index(path, cases, results):
    found = {}
    for record in read_jsonl(path):
        key = record["case_id"], record["arm"]
        if key in found or key not in results:
            raise ValueError("Duplicate score or score without matching result")
        validate_score(record, cases[key[0]], results[key])
        found[key] = record
    return found


def verify_execution_audit(results_path, result_count, audit_path=OUT / "execution_audit.json"):
    audit = json.loads(Path(audit_path).read_text())
    matching = [c for c in audit.get("checks", []) if c.get("name") == "saved_generation_payload_provenance"]
    summary = audit.get("summary", {}).get("saved_generation", {})
    if (audit.get("status") != "PASS" or result_count != 224 or len(matching) != 1
            or matching[0].get("status") != "PASS" or summary.get("results_sha256") != sha(results_path)
            or summary.get("result_count") != result_count):
        raise ValueError("Final payload audit must pass and bind the exact complete result file")
    return {"path": str(audit_path), "sha256": sha(audit_path), "results_sha256": summary["results_sha256"],
            "result_count": result_count}


def namespace(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{k: namespace(v) for k, v in value.items()})
    if isinstance(value, list):
        return [namespace(v) for v in value]
    return value


class RecoveryJournal(Journal):
    """Reuse durable successful responses; refuse every uncertain repeat."""
    def __init__(self, path):
        # Reject partial last lines before the unchanged Journal parser runs.
        events = read_jsonl(path)
        super().__init__(path)
        self.by_label, self.ends, self.claimed = {}, {}, set()
        request_ids = set()
        for event in events:
            if event["event"] == "request_start":
                if event["label"] in self.by_label or event["request_id"] in request_ids:
                    raise ValueError("Duplicate physical judge label")
                request_ids.add(event["request_id"])
                self.by_label[event["label"]] = event
            elif event["event"] == "request_end":
                if event["request_id"] in self.ends:
                    raise ValueError("Duplicate physical judge completion")
                self.ends[event["request_id"]] = event
            else:
                raise ValueError("Unknown physical journal event")
        if {r["request_id"] for r in self.by_label.values()} != set(self.ends):
            raise RuntimeError("Unknown/orphan physical judge request; manual recovery required")

    def request(self, client, label, kwargs):
        if kwargs.get("model") != JUDGE["model"] or kwargs.get("max_tokens") != 512 or kwargs.get("temperature") != 0:
            raise ValueError("Unexpected judge request configuration")
        with self.lock:
            if label in self.claimed:
                raise RuntimeError("Duplicate logical judge request in one run")
            self.claimed.add(label)
        previous = self.by_label.get(label)
        if previous is not None:
            if previous.get("payload_sha256") != digest(kwargs) or previous.get("payload") != kwargs or previous.get("sdk_max_retries") != 0:
                raise ValueError("Journal replay payload/configuration differs")
            end = self.ends[previous["request_id"]]
            if end.get("label") != label:
                raise ValueError("Journal request/completion labels differ")
            if end.get("success") is not True:
                raise RuntimeError("Previous physical request failed/unknown; no automatic retry")
            return namespace(end["response"])
        return super().request(client, label, kwargs)


def verify_probes(value):
    expected = {"model": JUDGE["model"], "max_tokens": 512, "temperature": 0,
                "evaluator_sha256": sha(EVALUATOR), "passed": 9, "total": 9}
    if any(value.get(k) != v for k, v in expected.items()):
        raise ValueError("Standing probe configuration/result differs")
    examples = [("Which city is the capital of France?", "Paris", "London"),
                ("What is 2 plus 3?", "5", "17"),
                ("What color is explicitly stated in the phrase red apple?", "red", "blue")]
    expected_rows = [(q, t, p, score) for q, t, wrong in examples for p, score in ((t, 1), ("", 0), (wrong, 0))]
    actual = value.get("results", [])
    if len(actual) != 9:
        raise ValueError("Expected the original nine probes")
    for row, (question, truth, prediction, score) in zip(actual, expected_rows):
        if (row.get("question"), row.get("ground_truth"), row.get("predicted_answer"), row.get("expected")) != (question, truth, prediction, score):
            raise ValueError("Probe content differs")
        if row.get("valid") is not True or not valid_judgment(row) or row["score"] != score:
            raise ValueError("Probe failed")
    return value


def run(args):
    frozen = verify_freeze()
    if frozen.get("judge") != JUDGE:
        raise ValueError("Frozen judge contract differs")
    if sha(args.cases) != sha(OUT / "case_candidates.jsonl"):
        raise ValueError("Scoring cases are not the complete frozen case manifest")
    cases = load_cases(args.cases)
    results = result_index(args.results, cases)
    scores = score_index(args.scores, cases, results)
    score_snapshot = sha(args.scores) if args.scores.exists() else None
    selected = {cid for cid, c in cases.items() if args.split == "all" or c["split"] == args.split}
    expected = {(cid, arm) for cid in selected for arm in ARMS}
    cache = {answer_key(c, c["method_input"]["predicted_answer"]):
             (historical_score(c)["raw_result"], {"kind": "frozen_original_score", "record_sha256": digest(historical_score(c))})
             for c in cases.values()}
    for key, score in scores.items():
        if not score["unresolved_judge"]:
            existing = cache.get(score["answer_key"])
            if existing is not None and existing[0]["score"] != score["score"]:
                raise ValueError("Conflicting judgments for the exact same case and prediction; inspect before reuse")
            cache[score["answer_key"]] = (score["raw_result"], {"kind": "T030_exact_answer_alias", "source_result": list(key)})
    groups = defaultdict(list)
    for key in sorted(expected & results.keys() - scores.keys()):
        groups[answer_key(cases[key[0]], results[key]["predicted_answer"])].append(key)
    summary = {"expected": len(expected), "available": len(expected & results.keys()),
               "missing_generations": len(expected - results.keys()), "missing_scores": len(expected - scores.keys()),
               "scored": len(expected & scores.keys()), "unresolved": sum(scores[k]["unresolved_judge"] for k in expected & scores.keys()),
               "unique_pending_answers": len(groups), "reusable_pending_answers": sum(k in cache for k in groups),
               "new_or_recoverable_answers": sum(k not in cache for k in groups), "api_allowed": args.action == "run"}
    if args.action == "check":
        events = read_jsonl(args.requests) if hasattr(args, "requests") else []
        starts = {e["request_id"] for e in events if e["event"] == "request_start"}
        ends = {e["request_id"] for e in events if e["event"] == "request_end"}
        summary["physical_requests"] = len(starts)
        summary["unknown_physical_requests"] = len(starts - ends)
        if args.probes.exists():
            verify_probes(json.loads(args.probes.read_text()))
            summary["probes"] = "passed"
        else:
            summary["probes"] = "pending"
        return summary
    if expected - results.keys():
        raise RuntimeError("All requested four-arm generations must finish before grading")
    if any(s["unresolved_judge"] for s in scores.values()):
        raise RuntimeError("Existing unresolved judgment; manual inspection required, no retry")
    audit_binding = verify_execution_audit(args.results, len(results))
    manifest = {"generation_freeze_sha256": sha(OUT / "freeze.json"), "judge": contract(),
                "transport": {"timeout_seconds": args.timeout, "max_retries": 0, "workers": args.workers},
                "results_sha256": audit_binding["results_sha256"], "result_count": audit_binding["result_count"],
                "sources": {str(p.relative_to(ROOT)): sha(p) for p in (
                    Path(__file__), ROOT / "src/t030/analyze.py", EVALUATOR, ROOT / "src/t021/judge.py")}}
    freeze_path = OUT / "grading_freeze.json"
    if freeze_path.exists():
        if json.loads(freeze_path.read_text()) != manifest:
            raise ValueError("Grading source freeze differs")
    else:
        save(freeze_path, manifest)
    args.scores.parent.mkdir(parents=True, exist_ok=True)
    with args.scores.with_suffix(".lock").open("a") as process_lock:
        fcntl.flock(process_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (sha(args.scores) if args.scores.exists() else None) != score_snapshot:
            raise RuntimeError("Scores changed before lock acquisition; restart the read-only check")
        journal = RecoveryJournal(args.requests)
        import httpx
        from openai import OpenAI
        logging.getLogger("httpx").setLevel(logging.WARNING)
        # Credentials are read only here, after validation and only for run.
        with OpenAI(api_key=args.api_key_file.read_text().strip(), base_url=args.base_url,
                    max_retries=0, timeout=args.timeout,
                    http_client=httpx.Client(trust_env=False, follow_redirects=False)) as client:
            verify_probes(run_probes(client, journal, args.probes, 512, args.workers))
            from evaluation.evaluate_responses import normalize_pages, process_item
            exact, by_question = {}, defaultdict(list)
            for case in cases.values():
                sample = case["evaluation_only"]["original_input"]
                key = sample["doc_id"], sample["question"], normalize_pages(sample["evidence_pages"])
                if key in exact and exact[key] != sample:
                    raise ValueError("Ambiguous exact reference identity")
                exact[key] = sample
                by_question[key[:2]].append(sample)
            output_lock = threading.RLock()

            def work(item):
                cache_key, aliases = item
                first = aliases[0]
                case, result = cases[first[0]], results[first]
                prediction = result["predicted_answer"]
                truncated = False
                if cache_key in cache:
                    raw, source = cache[cache_key]
                else:
                    label = "T030:grade:" + cache_key
                    source = {"kind": "completed_journal_replay" if label in journal.by_label else "new_judge",
                              "label": label, "path": str(args.requests.resolve())}
                    wrapper = Wrapper(client, journal, label)
                    raw = process_item({"input": case["evaluation_only"]["original_input"],
                                        "final_answer": prediction, "processed_response": prediction},
                                       wrapper, JUDGE["model"], exact, by_question, 512, 0., True)
                    truncated = wrapper.truncated
                valid = not truncated and raw_matches(raw, case, prediction)
                for key in aliases:
                    record = {"case_id": key[0], "arm": key[1], "split": case["split"],
                              "sample_id": case["sample_id"], "predicted_answer": prediction,
                              "identity_sha256": digest(identity(case)), "result_sha256": digest(results[key]),
                              "answer_key": cache_key, "judge_contract": contract(),
                              "score": raw["score"] if valid else None, "raw_result": raw,
                              "unresolved_judge": not valid, "judge_truncated": truncated,
                              "judgment_source": source, "automatic_retry": False,
                              "utc": datetime.now(timezone.utc).isoformat()}
                    append(args.scores, record, output_lock)
                return {"case_id": first[0], "aliases": len(aliases), "source": source["kind"], "unresolved": not valid}

            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for future in as_completed([pool.submit(work, item) for item in groups.items()]):
                    print(json.dumps(future.result()), flush=True)
    latest = score_index(args.scores, cases, results)
    summary.update(scored=len(expected & latest.keys()), unresolved=sum(latest[k]["unresolved_judge"] for k in expected & latest.keys()))
    if summary["unresolved"]:
        raise RuntimeError("Judge returned invalid/truncated/failed result; preserved unresolved, no retry")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "run"), nargs="?", default="check")
    parser.add_argument("--split", choices=("all", "dev", "confirm"), default="all")
    parser.add_argument("--cases", type=Path, default=OUT / "case_candidates.jsonl")
    parser.add_argument("--results", type=Path, default=OUT / "results.jsonl")
    parser.add_argument("--scores", type=Path, default=OUT / "scores.jsonl")
    parser.add_argument("--requests", type=Path, default=OUT / "judge_requests.jsonl")
    parser.add_argument("--probes", type=Path, default=OUT / "judge_probes.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=600,
                        help="Transport timeout; no SDK retries, matching recent standing-judge runs")
    parser.add_argument("--api-key-file", type=Path, default=Path("/home/yzx/doct/artifacts/secrets/gpt6luna_key"))
    parser.add_argument("--base-url", default="https://llm-api.net/v1")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    if args.timeout <= 0:
        parser.error("timeout must be positive")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
