"""Freeze a 72-case SDP review queue from fresh T021 results; never run a model.

This prepares stage 3. Page-annotation inclusion is a worksheet hint, and never a
causal diagnosis. Every stage remains pending original fact and trace review.
The T020 case set remains a separate known-problem check, excluded here by its
original sample inputs rather than by historical row-number assumptions.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any

from src.t021.prepare import OUT, ROOT, canonical, digest, sha


SEED = 20261021
QUOTAS = {"answerable_wrong": 36, "answerable_correct": 18,
          "NA_wrong": 9, "NA_correct": 9}
DEFAULT_T020 = ROOT / "research/results/T020/cohort.jsonl"
_CACHE: dict[tuple, tuple[tuple, dict | None]] = {}


def _signature(path: Path) -> tuple:
    if not path.exists():
        return (str(path), None)
    stat = path.stat()
    return (str(path), stat.st_size, stat.st_mtime_ns)


def _snapshot(path: Path) -> tuple[list[dict], dict]:
    """Read one complete append-only journal prefix, tolerating a partial tail."""
    raw = path.read_bytes()
    if path.suffix == ".jsonl":
        end = raw.rfind(b"\n") + 1
        complete = raw[:end]
        rows = [json.loads(line) for line in complete.splitlines() if line.strip()]
    else:
        complete = raw
        rows = json.loads(complete)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a row list: {path}")
    return rows, {"path": str(path.resolve()), "prefix_bytes": len(complete),
                  "prefix_sha256": hashlib.sha256(complete).hexdigest(),
                  "file_bytes_at_read": len(raw), "ignored_partial_tail_bytes": len(raw) - len(complete)}


def _json_file(path: Path) -> dict:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _pages(value: Any, allow_annotation_zero: bool = False) -> list[int]:
    if isinstance(value, str):
        value = ast.literal_eval(value)
    if value is None:
        return []
    if not isinstance(value, (list, tuple, set)):
        raise ValueError("Page annotations must be a list.")
    result = []
    for page in value:
        if type(page) is not int or page < 0 or (page == 0 and not allow_annotation_zero):
            raise ValueError(f"Invalid physical page annotation: {page!r}")
        result.append(page)
    return sorted(set(result))


def _identity(sample: dict) -> tuple:
    return (sample["doc_id"], sample["question"], sample["answer"],
            tuple(_pages(sample.get("evidence_pages", []), allow_annotation_zero=True)))


def _map_t020_exclusions(cohort: list[dict], historical: list[dict]) -> tuple[set[str], list[dict]]:
    if len(historical) != 60:
        raise ValueError(f"Expected the fixed T020 60-case cohort, found {len(historical)}.")
    exact: dict[str, list[str]] = {}
    identities: dict[tuple, list[str]] = {}
    for row in cohort:
        exact.setdefault(digest(row["input"]), []).append(row["sample_id"])
        identities.setdefault(_identity(row["input"]), []).append(row["sample_id"])
    mapped = []
    used: set[str] = set()
    for row in historical:
        sample = row["input"]
        matches = exact.get(digest(sample), [])
        mapping = "full_input_sha256"
        if not matches:
            matches = identities.get(_identity(sample), [])
            mapping = "exact_doc_question_answer_evidence_identity"
        if len(matches) != 1 or matches[0] in used:
            raise ValueError(f"Ambiguous or unmapped T020 input: {row.get('sample_id')}; no index fallback allowed.")
        used.add(matches[0])
        mapped.append({"historical_sample_id": row.get("sample_id"),
                       "t021_sample_id": matches[0], "mapping": mapping,
                       "historical_input_sha256": digest(sample)})
    return used, mapped


def _latest_scores(rows: list[dict]) -> dict[str, dict]:
    latest = {}
    for row in rows:
        if row.get("method") != "sdp":
            raise ValueError("The SDP score journal contains a different method.")
        sid = row["sample_id"]
        if sid in latest and row.get("attempt", -1) <= latest[sid].get("attempt", -1):
            raise ValueError(f"Non-increasing SDP judge attempts: {sid}")
        latest[sid] = row
    return latest


def _resolved(score: dict | None) -> bool:
    return bool(score and score.get("unresolved_judge") is False
                and not score.get("judge_truncated")
                and score.get("judge_model") == "gpt-6-luna"
                and type(score.get("score")) in (int, float) and score["score"] in (0, 1))


def _stratum(cohort_row: dict, score: dict) -> str:
    group = "NA" if cohort_row["input"]["answer"] == "Not answerable" else "answerable"
    return group + ("_correct" if score["score"] == 1 else "_wrong")


def _generation_fingerprint(result: dict, cohort_row: dict) -> str:
    return digest({"sample_id": result["sample_id"], "method": result["method"],
                   "predicted_answer": result["predicted_answer"],
                   "execution_status": result["execution_status"],
                   "input_sha256": cohort_row["input_sha256"]})


def _choose(pools: dict[str, list[str]]) -> list[tuple[str, str]]:
    rng = random.Random(SEED)
    selected = []
    for group, count in QUOTAS.items():
        selected.extend((sid, group) for sid in rng.sample(sorted(pools[group]), count))
    return sorted(selected)


def _page_hints(case: dict, result: dict) -> dict:
    """Use saved page metadata only. Do not open PDFs or read model fact claims."""
    raw_annotations = _pages(case["input"].get("evidence_pages", []), allow_annotation_zero=True)
    annotated = [page for page in raw_annotations if page > 0]
    base = {"hint_only": True, "causal_inference_permitted": False,
            "physical_page_numbering": "1-based", "annotated_pages": annotated,
            "unusable_annotation_values": [page for page in raw_annotations if page <= 0],
            "warning": "Page presence cannot establish that the page contains all necessary facts, that facts were read correctly, or why an answer failed."}
    if case["input"]["answer"] == "Not answerable":
        return {**base, "applicability": "NA_no_required_page_recall_inference",
                "all_annotations_in_candidate_union": None, "all_annotations_in_qa_union": None}
    if not annotated:
        return {**base, "applicability": "answerable_without_page_annotations",
                "all_annotations_in_candidate_union": None, "all_annotations_in_qa_union": None}
    candidates = result.get("candidates", [])
    qa = result.get("qa_inputs", [])
    candidate_rounds = [_pages(event["candidates"]) for event in candidates if "candidates" in event]
    qa_rounds = [_pages(event["pages_for_qa"]) for event in qa if "pages_for_qa" in event]
    if not qa_rounds and "pages_for_qa" in result:
        qa_rounds = [_pages(result["pages_for_qa"])]
    candidate_union = sorted({page for pages in candidate_rounds for page in pages})
    qa_union = sorted({page for pages in qa_rounds for page in pages})
    return {**base, "applicability": "annotated_answerable_page_inclusion_only",
            "candidate_round_pages": candidate_rounds, "qa_round_pages": qa_rounds,
            "candidate_page_union": candidate_union if candidate_rounds else None,
            "qa_page_union": qa_union if qa_rounds else None,
            "all_annotations_in_candidate_union": set(annotated) <= set(candidate_union) if candidate_rounds else None,
            "all_annotations_in_qa_union": set(annotated) <= set(qa_union) if qa_rounds else None}


def _worksheet(case: dict, result: dict) -> dict:
    questions = {
        "find_pages": "Identify the original pages and exact facts needed; check every saved candidate set against those pages.",
        "select_pages": "Check whether candidate pages containing necessary facts were actually given to each answer call; establish selection failure from original facts.",
        "read_facts": "Compare the original passage, table row, value or visual detail with the facts explicitly obtained by the model.",
        "use_evidence": "Check subject, year, unit, scope, fact completeness, merging and calculation against original evidence and the final answer.",
    }
    return {"sample_id": case["sample_id"], "diagnostic_stratum": case["diagnostic_stratum"],
            "question": case["input"]["question"], "doc_id": case["input"]["doc_id"],
            "sdp_score": case["sdp_score"], "execution_status": result["execution_status"],
            "trace_path": case["trace_path"], "predicted_answer": result["predicted_answer"],
            "review_status": "not_reviewed", "diagnosis_completed": False,
            "generation_failure_note": "Review generation/transport/extraction failure before fact-stage attribution." if result["execution_status"] != "success" else None,
            "annotation_page_hints": _page_hints(case, result),
            "stages": {name: {"review_status": "requires_original_fact_review", "review_question": question,
                              "original_evidence": [], "trace_observations": [], "conclusion": None}
                       for name, question in questions.items()},
            "primary_failure_stage": None, "reviewer": None, "reviewed_utc": None}


def _exclusive_write(path: Path, content: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())


def _jsonl(rows: list[dict]) -> bytes:
    return b"".join(canonical(row) + b"\n" for row in rows)


def _existing(destination: Path) -> dict:
    required = ("cohort.jsonl", "freeze.json", "worksheet.jsonl")
    missing = [name for name in required if not (destination / name).is_file()]
    if missing:
        return {"status": "needs_attention", "reason": "partial_diagnostic_freeze_no_overwrite",
                "missing_files": missing, "directory": str(destination)}
    freeze = _json_file(destination / "freeze.json")
    if sha(destination / "cohort.jsonl") != freeze["cohort_sha256"]:
        raise ValueError("Frozen diagnostic membership hash mismatch.")
    return {"status": "prepared", "count": freeze["count"], "diagnosis_completed": False,
            "directory": str(destination), "freeze_path": str(destination / "freeze.json"),
            "membership_sha256": freeze["membership_sha256"]}


def _prepare(output_root: Path, historical_path: Path) -> dict | None:
    destination = output_root / "diagnostic"
    if destination.exists():
        return _existing(destination)
    scores_path = output_root / "formal/sdp/scores.jsonl"
    common_path = output_root / "common200.jsonl"
    if not scores_path.exists() or not common_path.exists():
        return None
    common, common_snapshot = _snapshot(common_path)
    if len(common) != 200 or len({r["sample_id"] for r in common}) != 200:
        raise ValueError("The stage-3 gate requires the fixed common200.")
    source_freeze = _json_file(output_root / "freeze.json")
    if common_snapshot["prefix_sha256"] != source_freeze["files"]["common200.jsonl"]:
        raise ValueError("Common200 differs from the T021 metadata freeze.")
    score_rows, score_snapshot = _snapshot(scores_path)
    scores = _latest_scores(score_rows)
    unresolved = sorted(r["sample_id"] for r in common if not _resolved(scores.get(r["sample_id"])))
    if unresolved:
        return {"status": "waiting", "reason": "common200_SDP_scores_not_all_resolved",
                "resolved_common200": 200 - len(unresolved), "required_common200": 200}
    cohort_path, smoke_path = output_root / "cohort.jsonl", output_root / "smoke.jsonl"
    cohort, cohort_snapshot = _snapshot(cohort_path)
    if cohort_snapshot["prefix_sha256"] != source_freeze["files"]["cohort.jsonl"]:
        raise ValueError("Full cohort differs from the T021 metadata freeze.")
    cohort_by_id = {r["sample_id"]: r for r in cohort}
    if len(cohort_by_id) != len(cohort):
        raise ValueError("Duplicate frozen cohort IDs.")
    historical, historical_snapshot = _snapshot(historical_path)
    excluded_t020, mapping = _map_t020_exclusions(cohort, historical)
    smoke, smoke_snapshot = _snapshot(smoke_path)
    if smoke_snapshot["prefix_sha256"] != source_freeze["files"]["smoke.jsonl"]:
        raise ValueError("Smoke6 differs from the T021 metadata freeze.")
    if len(smoke) != 6:
        raise ValueError("Expected the fixed T021 smoke6.")
    excluded_smoke = set()
    for row in smoke:
        sid = row["sample_id"]
        if sid not in cohort_by_id or digest(row["input"]) != digest(cohort_by_id[sid]["input"]):
            raise ValueError(f"Smoke input does not match frozen cohort: {sid}")
        excluded_smoke.add(sid)
    results_path = output_root / "formal/sdp/results.jsonl"
    if not results_path.exists():
        return {"status": "waiting", "reason": "formal_SDP_generation_results_missing"}
    result_rows, result_snapshot = _snapshot(results_path)
    results = {}
    for row in result_rows:
        sid = row["sample_id"]
        if row.get("method") != "sdp" or sid not in cohort_by_id or sid in results:
            raise ValueError(f"Invalid or duplicate SDP generation identity: {sid}")
        if row["input"] != cohort_by_id[sid]["input"]:
            raise ValueError(f"Generation input changed for {sid}")
        results[sid] = row
    pools: dict[str, list[str]] = {group: [] for group in QUOTAS}
    for sid, score in scores.items():
        if sid not in cohort_by_id or sid not in results:
            raise ValueError(f"SDP judgment lacks a matching frozen generation: {sid}")
        if score["generation_fingerprint"] != _generation_fingerprint(results[sid], cohort_by_id[sid]):
            raise ValueError(f"SDP judgment fingerprint mismatch: {sid}")
        if _resolved(score) and sid not in excluded_t020 | excluded_smoke:
            pools[_stratum(cohort_by_id[sid], score)].append(sid)
    insufficient = {group: {"available": len(pools[group]), "required": count}
                    for group, count in QUOTAS.items() if len(pools[group]) < count}
    if insufficient:
        return {"status": "waiting", "reason": "fixed_diagnostic_quotas_not_yet_available",
                "insufficient_strata": insufficient, "quotas": QUOTAS,
                "eligible_counts": {group: len(pool) for group, pool in pools.items()}}
    selected = []
    for sid, group in _choose(pools):
        row = cohort_by_id[sid]
        selected.append({**row, "diagnostic_stratum": group, "sdp_score": scores[sid]["score"],
                         "sdp_score_attempt": scores[sid]["attempt"],
                         "generation_fingerprint": scores[sid]["generation_fingerprint"],
                         "execution_status": results[sid]["execution_status"],
                         "trace_path": results[sid]["trace_path"]})
    body = _jsonl(selected)
    manifest = {"version": "T021_diagnostic72_v1", "seed": SEED, "count": len(selected),
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "quotas": QUOTAS, "selected_ids": [r["sample_id"] for r in selected],
                "membership_sha256": digest([(r["sample_id"], r["diagnostic_stratum"]) for r in selected]),
                "cohort_sha256": hashlib.sha256(body).hexdigest(),
                "eligible_ids_by_stratum": {group: sorted(ids) for group, ids in pools.items()},
                "excluded_T020_mapping": mapping, "excluded_smoke_ids": sorted(excluded_smoke),
                "source_snapshots": {"T021_cohort": cohort_snapshot, "common200": common_snapshot,
                                     "SDP_results": result_snapshot, "SDP_scores": score_snapshot,
                                     "T020_cohort": historical_snapshot, "smoke6": smoke_snapshot},
                "diagnostic_code_sha256": sha(Path(__file__)),
                "selection_rule": "After common200 SDP judgments all resolve, stratified random selection from all currently resolved formal SDP cases; fixed quotas; metadata and scores only; no trace content used for selection.",
                "diagnosis_completed": False,
                "review_rule": "All four stages require original fact review; annotation-page presence is only a hint and never a cause label. No PDF or trace fact review performed by this preparation."}
    # Membership and source hashes are durable before worksheet preparation.
    # No existing file or partially created diagnostic directory is replaced.
    destination.mkdir(parents=True, exist_ok=False)
    _exclusive_write(destination / "cohort.jsonl", body)
    _exclusive_write(destination / "freeze.json", canonical(manifest) + b"\n")
    worksheets = [_worksheet(case, results[case["sample_id"]]) for case in selected]
    _exclusive_write(destination / "worksheet.jsonl", _jsonl(worksheets))
    return _existing(destination)


def maybe_prepare(output_root: Path = OUT, t020_cohort_path: Path = DEFAULT_T020) -> dict | None:
    """Poll cheaply; prepare once when ready, or return an explicit waiting state.

    This function performs filesystem reads/writes only. It never imports model
    code, invokes a scorer, opens PDFs, or reads the selected trace contents.
    """
    output_root, t020_cohort_path = Path(output_root), Path(t020_cohort_path)
    files = [output_root / name for name in (
        "formal/sdp/scores.jsonl", "formal/sdp/results.jsonl", "common200.jsonl",
        "cohort.jsonl", "smoke.jsonl", "freeze.json", "diagnostic/cohort.jsonl",
        "diagnostic/freeze.json", "diagnostic/worksheet.jsonl")]
    files.append(t020_cohort_path)
    key = (str(output_root.resolve()), str(t020_cohort_path.resolve()))
    signature = tuple(_signature(path) for path in files)
    if key in _CACHE and _CACHE[key][0] == signature:
        return _CACHE[key][1]
    try:
        result = _prepare(output_root, t020_cohort_path)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        result = {"status": "needs_attention", "reason": "diagnostic_preparation_validation_failed",
                  "error": f"{type(exc).__name__}: {exc}", "diagnosis_completed": False}
    # Cache the signatures observed before reading. A journal may append during
    # preparation; caching its newer signature with an older waiting state could
    # otherwise suppress the final readiness check indefinitely.
    _CACHE[key] = (signature, result)
    return result


if __name__ == "__main__":
    print(json.dumps(maybe_prepare(), ensure_ascii=False, indent=2))
