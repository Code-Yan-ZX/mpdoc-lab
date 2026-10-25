"""Read-only execution replay and a necessary-condition nonlexical upper bound.

This analysis changes neither the frozen miner nor the source-certification gate.
Each fixed (sample, proposed page) can count at most once, even if several
annotated reference pages pass the observable rule. No answer-literal-hit filter
is used to infer that a semantic same-answer pair is absent. Missing native text
only prevents measuring this particular frozen lexical gate; it says nothing
about visual source content. No source semantic judgment or QA grading occurs.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.t039 import audit, mine


def _page(value: Any, total: int) -> bool:
    return type(value) is int and 1 <= value <= total


def _profile_valid(profile: Any, native_status: Any) -> bool:
    """Validate measurement metadata, without treating it as a source label."""
    if native_status not in {"available", "unknown_no_valid_native_text"} or not isinstance(profile, dict):
        return False
    conditions = profile.get("condition_presence")
    if not isinstance(conditions, list) or not conditions:
        return False
    for condition in conditions:
        if (not isinstance(condition, dict) or condition.get("type") not in {"entity", "year", "metric", "scope"}
                or not isinstance(condition.get("text"), str) or not condition["text"].strip()
                or not isinstance(condition.get("condition_id"), str)
                or type(condition.get("present")) is not bool
                or type(condition.get("rule_evaluable")) is not bool):
            return False
    subject_year = [c for c in conditions if c["type"] in {"entity", "year"}]
    evaluable = bool(subject_year) and all(c["rule_evaluable"] for c in subject_year)
    passed = evaluable and all(c["present"] for c in subject_year)
    return profile.get("subject_year_presence_rule_evaluable") is evaluable and profile.get("subject_year_presence_rule_pass") is passed


def _selected_pages(case: Mapping[str, Any], total: int) -> list[tuple[int, str]]:
    ranking = case["lexical_page_ranking"]
    if (not isinstance(ranking, list) or len(ranking) != total
            or {r["page_1based"] for r in ranking} != set(range(1, total + 1))
            or any(not _page(r["page_1based"], total) or type(r.get("bm25")) not in (int, float) or not math.isfinite(r["bm25"]) for r in ranking)):
        raise ValueError("incomplete or invalid full-page lexical ranking")
    ordered = sorted(ranking, key=lambda row: (-row["bm25"], row["page_1based"]))
    if ordered != ranking:
        raise ValueError("stored full-page ranking violates frozen score/page tie order")
    validation = mine.reference_profile(case.get("reference_annotation_native"), total)
    if validation != case.get("reference_validation") or validation["reference_page_ids"] != case.get("reference_page_ids"):
        raise ValueError("reference annotation was repaired or its unknown status changed")
    if not validation["valid"]:
        return []
    eligible = [r for r in ranking if r["page_1based"] not in validation["reference_page_ids"]]
    selected: list[tuple[int, str]] = []
    for slot in range(3):
        available = [r for r in eligible if slot in r["proposal_slot_eligibility"] and r["page_1based"] not in {p for p, _ in selected}]
        if available:
            selected.append((available[0]["page_1based"], mine.RULES["slots"][slot]))
    for row in eligible:
        if len(selected) == 4:
            break
        if row["page_1based"] not in {p for p, _ in selected}:
            selected.append((row["page_1based"], mine.RULES["slots"][3]))
    return selected


def analyze_records(identity_rows: Sequence[Mapping[str, Any]], cases: Sequence[Mapping[str, Any]], flat_candidates: Sequence[Mapping[str, Any]]) -> dict:
    """Compute an optimistic upper bound only after complete execution checks."""
    errors: list[str] = []
    identities = {row["sample_id"]: row for row in identity_rows}
    if (not 40 <= len(identity_rows) <= 80 or len(identities) != len(identity_rows)
            or len({r["pdf_sha256"] for r in identity_rows}) < 40
            or max(Counter(r["pdf_sha256"] for r in identity_rows).values(), default=0) > 2):
        errors.append("cohort violates the frozen question/PDF denominator")
    if [r.get("sample_id") for r in cases] != list(identities):
        errors.append("case outputs do not preserve the entire frozen cohort and order")
    flattened: list[Mapping[str, Any]] = []
    opportunities: list[dict] = []
    seen_pairs: set[tuple] = set()
    native_unmeasurable = 0
    unknown_case_count = 0
    for case in cases:
        sid = case.get("sample_id")
        identity = identities.get(sid)
        if identity is None:
            errors.append("case identity absent from frozen cohort")
            continue
        if any(case.get(key) != identity.get(key) for key in ("pdf_sha256", "question_sha256")) or case.get("total_physical_pages") != identity["total_pages"]:
            errors.append(f"{sid}: case/PDF/question binding differs")
        try:
            expected = _selected_pages(case, identity["total_pages"])
            by_page = {r["page_1based"]: r for r in case["lexical_page_ranking"]}
        except (ValueError, KeyError, TypeError) as error:
            errors.append(f"{sid}: {type(error).__name__} in frozen selection replay")
            continue
        candidates = case.get("candidates", [])
        if not isinstance(candidates, list) or len(candidates) > 4:
            errors.append(f"{sid}: invalid candidate count")
            continue
        if [(c.get("candidate_page_id"), c.get("selection_slot")) for c in candidates] != expected:
            errors.append(f"{sid}: candidate slot selection differs from frozen ranking replay")
        if not case["reference_validation"]["valid"]:
            unknown_case_count += 1
        for rank, candidate in enumerate(candidates, 1):
            flattened.append(candidate)
            cid, page = candidate.get("candidate_id"), candidate.get("candidate_page_id")
            key = (sid, page)
            if key in seen_pairs:
                errors.append(f"{sid}: duplicate sample/candidate-page pair")
            seen_pairs.add(key)
            if (candidate.get("sample_id") != sid or candidate.get("pdf_sha256") != identity["pdf_sha256"]
                    or candidate.get("candidate_rank") != rank
                    or candidate.get("candidate_sha256") != audit.canonical_sha256(candidate)
                    or candidate.get("certification_status") != "unknown"
                    or candidate.get("candidate_is_negative") is not None):
                errors.append(f"{cid}: malformed, changed, or semantically prelabelled candidate")
            references = case["reference_page_ids"]
            if candidate.get("reference_page_ids") != references or page in references:
                errors.append(f"{cid}: changed reference/candidate identity")
            refs = candidate.get("reference_lexical", {})
            if not isinstance(refs, dict) or set(refs) != {str(p) for p in references}:
                errors.append(f"{cid}: incomplete positive-anchor measurement metadata")
                continue
            malformed = not _profile_valid(candidate.get("lexical"), candidate.get("native_text_status"))
            for anchor in references:
                profile = refs[str(anchor)]
                keys = ("bm25", "native_text_status", "condition_presence", "all_subject_year_present", "subject_year_presence_rule_evaluable", "subject_year_presence_rule_pass")
                expected_profile = {key: by_page[anchor][key] for key in keys}
                if profile != expected_profile:
                    errors.append(f"{cid}: anchor measurements differ from all-page frozen records")
                malformed |= not _profile_valid(profile, profile.get("native_text_status"))
            current = by_page.get(page, {})
            if any(candidate.get("lexical", {}).get(key) != current.get(key) for key in ("bm25", "condition_presence", "all_subject_year_present", "subject_year_presence_rule_evaluable", "subject_year_presence_rule_pass")) or candidate.get("native_text_status") != current.get("native_text_status"):
                errors.append(f"{cid}: candidate measurements differ from full-page records")
            if malformed:
                errors.append(f"{cid}: missing or contradictory measurement profile; no stop certificate")
            anchors = [p for p in references if audit._controls(candidate, p)["nonlexical_observable_requirements"]]
            # Malformed metadata is conservatively retained as possible, never
            # turned into zero opportunities that could manufacture a stop.
            possible = bool(anchors) or malformed
            if candidate.get("native_text_status") == "unknown_no_valid_native_text":
                native_unmeasurable += 1
            opportunities.append(dict(candidate_id=cid, sample_id=sid, pdf_sha256=identity["pdf_sha256"], candidate_page_id=page, possible_for_frozen_nonlexical_gate=possible, eligible_annotated_anchor_pages=anchors, reason="potential_only_source_certification_still_required" if anchors else "metadata_incomplete_kept_optimistically" if malformed else "fails_observable_necessary_conditions_not_a_source_absence_claim"))
    if list(flat_candidates) != flattened:
        errors.append("flattened candidate file differs from complete case outputs/order")
    possible = [r for r in opportunities if r["possible_for_frozen_nonlexical_gate"]]
    upper = len(possible)
    certified = not errors
    stop = certified and upper < audit.THRESHOLDS["min_nonlexical_pairs"]
    return dict(
        kind="necessary_condition_upper_bound_not_semantic_certification_or_QA_accuracy",
        input_integrity_passed=certified, errors=errors,
        status="NONLEXICAL_GATE_UNREACHABLE_UNDER_FROZEN_RULES" if stop else "OPPORTUNITY_REMAINS_NO_SEMANTIC_CONCLUSION" if certified else "INPUT_INCONSISTENCY_NO_STOP_CERTIFICATE",
        mechanical_stop_supported=stop, nonlexical_gate_threshold=audit.THRESHOLDS["min_nonlexical_pairs"],
        counts=dict(cohort_questions=len(identity_rows), cohort_pdfs=len({r["pdf_sha256"] for r in identity_rows}), case_outputs=len(cases), fixed_candidate_pairs=len(flattened), unknown_reference_cases=unknown_case_count, nonlexical_possible_pair_upper_bound=upper, possible_questions=len({r["sample_id"] for r in possible}), possible_pdfs=len({r["pdf_sha256"] for r in possible}), proposed_pages_with_unmeasurable_native_text=native_unmeasurable),
        opportunities=opportunities,
        limitations=["Every potential pair still needs two independent original-source certifications; an opportunity is not a valid negative or a repair.", "No answer-hit exclusion is used. Native text being unavailable does not establish absence of evidence in a visual page.", "This bounds only the frozen measurable nonlexical subgroup among the fixed proposed pages/annotated reference anchors, not all document evidence or alternative methods.", "Source review is not the standing QA correctness evaluator; no QA gain or SOTA inference is made."],
    )


def execution_report(*, selection_receipt: Path, mining_index: Path, mining_freeze: Path, baseline_protection: Path | None = None) -> dict:
    """Verify immutable files and replay actual CPU features without printing text."""
    selection = json.loads(selection_receipt.read_text())
    frozen = json.loads(mining_freeze.read_text())
    index = json.loads(mining_index.read_text())
    if selection.get("passed") is not True or index.get("status") != "MINED_PROPOSALS_NOT_LABELS":
        raise ValueError("preparation/mining receipts incomplete")
    if frozen["mine_source_sha256"] != mine.sha(mine.__file__) or frozen["rules_sha256"] != mine.digest(mine.RULES):
        raise ValueError("frozen miner source/rules differ")
    if index["cohort_sha256"] != selection["cohort"]["sha256"] or index["cohort_sha256"] != frozen["cohort_sha256"] or index["labels_sha256"] != frozen["labels_sha256"] or index["rules_sha256"] != frozen["rules_sha256"]:
        raise ValueError("cohort/labels/rules freeze mismatch")
    if mine.sha(selection["identity"]["path"]) != selection["identity"]["sha256"] or mine.sha(selection["cohort"]["path"]) != selection["cohort"]["sha256"]:
        raise ValueError("frozen cohort identities changed")
    labels_path = Path(frozen.get("labels_path", Path(selection["cohort"]["path"]).parent / "labels.jsonl"))
    if mine.sha(labels_path) != frozen["labels_sha256"]:
        raise ValueError("frozen native label file changed")
    # These private strings are consumed only by deterministic CPU replay, never
    # printed or interpreted as semantic/QA correctness judgments by this tool.
    cohort = {r["sample_id"]: r for r in mine.rows(selection["cohort"]["path"])}
    labels = {r["sample_id"]: r for r in mine.rows(labels_path)}
    if set(cohort) != set(labels):
        raise ValueError("full native-label denominator differs from cohort")
    candidate_path = Path(index["candidates_path"])
    if mine.sha(candidate_path) != index["candidates_sha256"]:
        raise ValueError("fixed candidate file changed")
    cases = []
    sources_checked: dict[str, str] = {}
    native_sources: dict[str, dict] = {}
    pdfs_checked: dict[str, str] = {}
    for row in index["cases"]:
        path = Path(row["path"])
        if mine.sha(path) != row["sha256"]:
            raise ValueError("per-case result changed")
        case = json.loads(path.read_text())
        if row["sample_id"] != case["sample_id"] or row["pdf_sha256"] != case["pdf_sha256"] or row["candidates"] != len(case["candidates"]):
            raise ValueError("per-case index denominator differs")
        source_path, source_hash = case["source_index_path"], case["source_index_sha256"]
        if source_path not in sources_checked:
            sources_checked[source_path] = mine.sha(source_path)
        if sources_checked[source_path] != source_hash:
            raise ValueError("full native source index changed")
        if any(c.get("source_index_path") != source_path or c.get("source_index_sha256") != source_hash for c in case["candidates"]):
            raise ValueError("candidate-to-native-source binding differs")
        if source_path not in native_sources:
            native_sources[source_path] = json.loads(Path(source_path).read_text())
        public, label = cohort[case["sample_id"]], labels[case["sample_id"]]
        if public["pdf_path"] not in pdfs_checked:
            pdfs_checked[public["pdf_path"]] = mine.sha(public["pdf_path"])
        if pdfs_checked[public["pdf_path"]] != public["pdf_sha256"]:
            raise ValueError("original physical PDF changed")
        replay = mine.mine_case(public, label, native_sources[source_path])
        replay["source_index_path"], replay["source_index_sha256"] = source_path, source_hash
        for candidate in replay["candidates"]:
            candidate.pop("candidate_sha256")
            candidate["source_index_path"], candidate["source_index_sha256"] = source_path, source_hash
            candidate["candidate_sha256"] = mine.digest(candidate)
        if replay != case:
            raise ValueError("full CPU feature/ranking/selection replay differs from stored case")
        cases.append(case)
    report = analyze_records(mine.rows(selection["identity"]["path"]), cases, mine.rows(candidate_path))
    if index["questions"] != report["counts"]["cohort_questions"] or index["candidates"] != report["counts"]["fixed_candidate_pairs"]:
        raise ValueError("global mining denominator differs")
    if index.get("model_calls") != 0 or index.get("gpu_calls") != 0:
        raise ValueError("CPU-only mining contract violated")
    report["recorded_mining_model_calls"] = index["model_calls"]
    report["recorded_mining_gpu_calls"] = index["gpu_calls"]
    report["source_index_files_sha_verified"] = len(sources_checked)
    report["original_PDF_files_sha_verified"] = len(pdfs_checked)
    report["full_native_feature_case_replays"] = len(cases)
    paths = [selection_receipt, mining_index, mining_freeze, candidate_path, labels_path, Path(selection["identity"]["path"]), Path(selection["cohort"]["path"]), Path(mine.__file__), Path(audit.__file__), Path(__file__), Path(__file__).with_name("test_opportunity_bound.py")]
    report["source_sha256"] = {str(path.resolve()): mine.sha(path) for path in paths}
    if baseline_protection is not None:
        # The final closeout, rather than this opportunity analysis, checks every
        # protected asset and the full study call ledger against this snapshot.
        report["baseline_protection_snapshot_sha256"] = mine.sha(baseline_protection)
        report["baseline_full_closeout_pending"] = True
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selection-receipt", required=True, type=Path)
    parser.add_argument("--mining-index", required=True, type=Path)
    parser.add_argument("--mining-freeze", required=True, type=Path)
    parser.add_argument("--baseline-protection", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    report = execution_report(selection_receipt=args.selection_receipt, mining_index=args.mining_index, mining_freeze=args.mining_freeze, baseline_protection=args.baseline_protection)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    wire = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    if args.output.exists() and args.output.read_text() != wire:
        raise ValueError("preserve existing analysis; use another output path")
    args.output.write_text(wire)
    print(json.dumps({key: value for key, value in report.items() if key in {"kind", "status", "counts", "mechanical_stop_supported", "input_integrity_passed", "errors"}}, ensure_ascii=False, sort_keys=True))
    return 0 if report["input_integrity_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
