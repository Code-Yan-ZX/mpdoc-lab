"""T039 source-relation certification gate; no QA grading or model inference.

The miner proposes *unknown* candidates. Two predeclared, independent reviewers
must inspect the original physical pages. A countable pair replaces one certified
support page with a proposed page while preserving the shared context. Both
reviewers must agree on that exchange and its source relation. Keyword matches,
answer-string occurrences, official evidence annotations, and this program are
not semantic judges.

This module was designed before reading any new sample bodies. ``--rubric``
prints the predeclared review schema. File checks establish identity, not that a
reviewer really inspected a page or that its semantic judgment is true.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta, timezone
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence
import unicodedata


SCHEMA_VERSION = "t039-source-exchange-v1"
THRESHOLDS = {
    "max_questions": 80,
    "max_questions_per_pdf": 2,
    "max_candidates_per_question": 4,
    "min_cohort_pdfs": 40,
    "min_certified_pairs": 24,
    "min_certified_pdfs": 12,
    "min_same_answer_pairs": 8,
    "min_nonlexical_pairs": 8,
}
REQUIRED_YES = {
    "question_single_value_unique": "The original question has one determinate target; do not repair its scope.",
    "positive_set_supports_target": "Anchor plus shared context supports every fact needed for that target.",
    "swapped_set_lacks_target_support": "Replacing only the anchor leaves the target relation unsupported.",
    "candidate_focus_is_inapplicable": "The proposed occurrence has a source-certified applicability mismatch.",
    "no_equivalent_support_in_candidate": "The entire candidate page has no equivalent applicable support, including elsewhere with the right value.",
    "no_equivalent_support_in_shared_context": "Unchanged context does not independently preserve equivalent support after the exchange.",
    "all_answer_occurrences_checked": "Inspect every relevant answer occurrence, not only the miner's highlighted occurrence.",
    "source_context_sufficient": "Resolve table headers, continuations, definitions, and necessary scope context; unresolved context is unknown.",
    "full_pages_checked": "Inspect complete original physical pages for both evidence sets, not only excerpts or highlights.",
    "physical_page_provenance_checked": "Independently load/check the original PDF and physical-page identity; do not trust one shared render cache without checking its correspondence.",
    "units_and_scale_checked": "Check units, scaling, percentages, and denominators explicitly; do not equate 100 thousand and 100 million.",
    "polarity_and_negation_checked": "Check signs, negation, loss/profit, and absence claims; do not strip these during matching.",
    "natural_source_verified": "All page contents are real source pages, without synthetic row/value/page modifications.",
}
SUBGROUP_FIELDS = (
    "same_answer_literal", "signed_value_and_unit_comparable",
    "nontrivial_answer_collision", "not_separable_by_subject_year_presence",
)
TRI = {"yes", "no", "unknown"}
RELATION_FIELDS = ("subject", "time", "metric", "unit", "scope", "polarity")
REPETITION_CLASSES = {"ordinary", "zero_one", "yes_no", "common_short", "unknown"}
RUBRIC = {
    "schema_version": SCHEMA_VERSION,
    "certification_level": ["full_support_exchange", "source_relation_only", "unknown"],
    "required_yes": REQUIRED_YES,
    "subgroups": {
        "same_answer_literal": "Compare complete source answer expressions, not substrings of different numbers.",
        "signed_value_and_unit_comparable": "Same-answer subgroup also requires comparable signed values and units; incompatible units may still form an ordinary certified pair.",
        "nontrivial_answer_collision": "A generic 0/1/yes/no occurrence alone is insufficient; explain the concrete applicable/inapplicable source relations.",
        "not_separable_by_subject_year_presence": "Both pages pass the same subject/year literal-presence rule, but relation applicability differs. Keyword cooccurrence cannot certify this field.",
    },
    "required_review_fields": [
        "schema_version", "candidate_id", "candidate_sha256", "reviewer_id",
        "review_session_id", "reviewed_at_utc", "review_input_sha256", "independence",
        "review_input_path",
        "certification_level", "positive_anchor_page_id", "shared_context_page_ids",
        "focus_relation", "viewed_pages", "judgments", "positive_witness",
        "negative_witness", "answer_repetition_class", "subgroup_rationale", "notes",
    ],
    "independence": {
        "other_review_seen": False,
        "used_automatic_label_as_judgment": False,
        "review_is_independent": True,
    },
    "focus_relation": {field: "common question-only canonical target string or null if not applicable; this target is not a source-certification label" for field in RELATION_FIELDS},
    "witness": {
        "page_id": "1-based physical page",
        "quote": "verbatim source text or explicitly identified visual transcription",
        "bbox": "[x0,y0,x1,y1], positive finite source-page coordinates",
        "relation_explanation": "Explain what the quoted/visual occurrence supports and why its scope applies or fails.",
    },
    "viewed_pages": [{"page_id": "physical page", "pdf_sha256": "PDF hash", "render_path": "local original-page render", "render_sha256": "file hash"}],
    "adjudication": "Exactly the two predeclared reviewers; any unknown, disagreement, missing source, or incompatible exchange is uncounted. No majority-vote rescue.",
    "scope": "Source relationship certification only; never a replacement for the standing QA evaluator.",
}


def canonical_sha256(row: Mapping[str, Any]) -> str:
    """Bind the entire unknown candidate, including all miner fields."""
    body = {key: value for key, value in row.items() if key != "candidate_sha256"}
    wire = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(wire.encode()).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _hash(value: Any) -> bool:
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _id(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _page(value: Any, total: int) -> bool:
    return type(value) is int and 1 <= value <= total


def _utc(value: str) -> datetime:
    result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if result.tzinfo is None:
        raise ValueError("timestamp lacks timezone")
    return result.astimezone(timezone.utc)


def _text(value: Any) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split()) if isinstance(value, str) else ""


def _relation(value: Any) -> tuple | None:
    if not isinstance(value, dict) or set(value) != set(RELATION_FIELDS):
        return None
    if any(v is not None and not _text(v) for v in value.values()):
        return None
    if not any(_text(value[k]) for k in ("subject", "time", "metric", "scope")):
        return None
    return tuple(None if value[k] is None else _text(value[k]) for k in RELATION_FIELDS)


def _witness(value: Any, allowed_pages: set[int]) -> bool:
    if not isinstance(value, dict) or type(value.get("page_id")) is not int or value["page_id"] not in allowed_pages:
        return False
    if not _text(value.get("quote")) or not _text(value.get("relation_explanation")):
        return False
    box = value.get("bbox")
    if not isinstance(box, list) or len(box) != 4:
        return False
    if any(type(x) not in (int, float) or not (-float("inf") < x < float("inf")) for x in box):
        return False
    return 0 <= box[0] < box[2] and 0 <= box[1] < box[3]


def _controls(candidate: Mapping[str, Any], anchor: int) -> dict:
    """Report frozen lexical controls; never infer semantic applicability."""
    result = {"testable": False, "positive_bm25": None, "candidate_bm25": None, "bm25_separates": None, "presence_separates": None, "nonlexical_observable_requirements": False}
    reference = candidate.get("reference_lexical", {})
    positive = reference.get(str(anchor)) if isinstance(reference, dict) else None
    negative = candidate.get("lexical")
    if not isinstance(positive, dict) or not isinstance(negative, dict):
        return result
    ps, ns = positive.get("bm25"), negative.get("bm25")
    if type(ps) in (int, float) and math.isfinite(ps) and type(ns) in (int, float) and math.isfinite(ns):
        result.update(positive_bm25=ps, candidate_bm25=ns, bm25_separates=ps > ns or (ps == ns and anchor < candidate["candidate_page_id"]))
    if positive.get("native_text_status") != "available" or candidate.get("native_text_status", negative.get("native_text_status")) != "available":
        return result
    profiles = []
    for page in (positive, negative):
        conditions = page.get("condition_presence")
        if not isinstance(conditions, list) or not conditions or any(not isinstance(c, dict) or not _id(c.get("condition_id")) or not _text(c.get("text")) or type(c.get("present")) is not bool or not isinstance(c.get("type"), str) or c["type"] not in {"entity", "year", "metric", "scope"} for c in conditions):
            return result
        definitions = [(c["condition_id"], c["type"], c["text"]) for c in conditions]
        subject_year = [c for c in conditions if c["type"] in {"entity", "year"}]
        evaluable = bool(subject_year) and all(c.get("rule_evaluable") is True for c in subject_year)
        passed = evaluable and all(c["present"] for c in subject_year)
        if not evaluable or page.get("subject_year_presence_rule_evaluable") is not evaluable or page.get("subject_year_presence_rule_pass") is not passed:
            return result
        profiles.append((definitions, passed, {c["type"] for c in conditions}))
    if profiles[0][0] != profiles[1][0]:
        return result
    has_subject_and_other = "entity" in profiles[0][2] and bool(profiles[0][2] & {"year", "metric", "scope"})
    result.update(testable=True, presence_separates=profiles[0][1] and not profiles[1][1], nonlexical_observable_requirements=has_subject_and_other and profiles[0][1] and profiles[1][1])
    return result


def make_review_template(*, candidate_id: str, candidate_sha256: str,
                         reviewer_id: str, review_session_id: str,
                         review_input_path: str, review_input_sha256: str,
                         focus_relation: Mapping[str, Any]) -> dict:
    """Uncertified template; packet construction never counts as page viewing."""
    return {
        "schema_version": SCHEMA_VERSION, "candidate_id": candidate_id,
        "candidate_sha256": candidate_sha256, "reviewer_id": reviewer_id,
        "review_session_id": review_session_id, "reviewed_at_utc": None,
        "review_input_path": review_input_path, "review_input_sha256": review_input_sha256,
        "independence": {key: None for key in RUBRIC["independence"]},
        "certification_level": "unknown", "positive_anchor_page_id": None,
        "shared_context_page_ids": [], "focus_relation": dict(focus_relation),
        "viewed_pages": [],
        "judgments": {key: "unknown" for key in (*REQUIRED_YES, *SUBGROUP_FIELDS)},
        "positive_witness": None, "negative_witness": None,
        "answer_repetition_class": "unknown", "subgroup_rationale": "", "notes": "",
    }


def audit_records(
    cohort_rows: Iterable[Mapping[str, Any]],
    candidate_rows: Iterable[Mapping[str, Any]],
    review_rows: Iterable[Mapping[str, Any]],
    *,
    expected_reviewers: Sequence[str],
    expected_review_inputs: Mapping[str, Mapping[str, Any]],
    started_at: str,
    deadline_at: str,
    as_of: str,
) -> dict:
    """Audit identities and independent source attestations, without QA grading.

    No semantic label is synthesized from miner lexical fields. They are merely
    bound by the candidate hash. ``as_of`` is the frozen decision time so later
    read-only reproduction does not move an on-time decision past its deadline.
    Actual PDF/render bytes must exist and match; no file-verification bypass is
    exposed by either the library or CLI.
    """
    cohort_rows, candidate_rows, review_rows = list(cohort_rows), list(candidate_rows), list(review_rows)
    errors: list[str] = []
    cache: dict[str, str | None] = {}

    def check_file(path: Any, expected: Any, where: str) -> bool:
        if not _id(path) or not _hash(expected):
            errors.append(f"{where}: invalid file binding")
            return False
        absolute = str(Path(path).resolve())
        if absolute not in cache:
            try:
                cache[absolute] = file_sha256(absolute)
            except OSError:
                cache[absolute] = None
        if cache[absolute] != expected:
            errors.append(f"{where}: missing file or SHA mismatch")
            return False
        return True

    reviewers = list(expected_reviewers)
    if len(reviewers) != 2 or not all(_id(x) for x in reviewers) or len(set(reviewers)) != 2:
        errors.append("exactly two distinct predeclared reviewers required")
    try:
        start, deadline, decision = map(_utc, (started_at, deadline_at, as_of))
        if not start <= decision <= deadline or not timedelta(0) < deadline - start <= timedelta(days=1):
            errors.append("decision outside the predeclared at-most-one-day window")
    except (ValueError, TypeError, AttributeError):
        errors.append("invalid UTC/tz-aware decision window")
        start = deadline = decision = datetime.min.replace(tzinfo=timezone.utc)

    cohort: dict[str, Mapping[str, Any]] = {}
    pdf_ids: set[str] = set()
    invalid_cohort: set[str] = set()
    for row in cohort_rows:
        if not isinstance(row, Mapping):
            errors.append("cohort row must be an object")
            continue
        sid = row.get("sample_id")
        if not _id(sid) or sid in cohort:
            errors.append("cohort: missing or duplicate sample_id")
            continue
        previous_errors = len(errors)
        if not _id(row.get("doc_id")) or type(row.get("total_pages")) is not int or row["total_pages"] < 1:
            errors.append(f"cohort {sid}: invalid document identity")
        for key in ("pdf_sha256", "question_sha256", "answer_sha256"):
            if not _hash(row.get(key)):
                errors.append(f"cohort {sid}: invalid {key}")
        check_file(row.get("pdf_path"), row.get("pdf_sha256"), f"cohort {sid} PDF")
        cohort[sid] = row
        if _hash(row.get("pdf_sha256")):
            pdf_ids.add(row["pdf_sha256"])
        if len(errors) != previous_errors:
            invalid_cohort.add(sid)
    if len(cohort_rows) > THRESHOLDS["max_questions"] or len(cohort) != len(cohort_rows):
        errors.append("cohort exceeds 80-question cap or contains duplicate identities")
    if any(n > THRESHOLDS["max_questions_per_pdf"] for n in Counter(row.get("pdf_sha256") for row in cohort.values() if _hash(row.get("pdf_sha256"))).values()):
        errors.append("cohort exceeds two questions per physical PDF")

    candidates: dict[str, Mapping[str, Any]] = {}
    seen_pairs: set[tuple] = set()
    invalid_candidates: set[str] = set()
    for row in candidate_rows:
        if not isinstance(row, Mapping):
            errors.append("candidate row must be an object")
            continue
        cid, sid = row.get("candidate_id"), row.get("sample_id")
        if not _id(cid) or cid in candidates:
            errors.append("candidate: missing or duplicate candidate_id")
            continue
        candidates[cid] = row
        previous_errors = len(errors)
        member = cohort.get(sid) if _id(sid) else None
        if member is None:
            errors.append(f"candidate {cid}: sample not in frozen cohort")
            invalid_candidates.add(cid)
            continue
        total = member.get("total_pages", 0)
        if type(total) is not int:
            total = 0
        if row.get("pdf_sha256") != member.get("pdf_sha256"):
            errors.append(f"candidate {cid}: PDF identity mismatch")
        if "pdf_path" in row:
            check_file(row["pdf_path"], member.get("pdf_sha256"), f"candidate {cid} PDF")
        page = row.get("candidate_page_id")
        references = row.get("reference_page_ids")
        if not _page(page, total) or not isinstance(references, list) or not references or any(not _page(p, total) for p in references):
            errors.append(f"candidate {cid}: invalid 1-based physical pages")
        elif len(set(references)) != len(references) or page in references:
            errors.append(f"candidate {cid}: duplicate or overlapping reference/candidate pages")
        key = (sid, page if type(page) is int else None)
        if key in seen_pairs:
            errors.append(f"candidate {cid}: duplicate sample/candidate-page pair")
        seen_pairs.add(key)
        if row.get("certification_status", "unknown") != "unknown":
            errors.append(f"candidate {cid}: miner supplied a semantic certification")
        if row.get("candidate_is_negative") is not None:
            errors.append(f"candidate {cid}: miner asserted a negative label")
        try:
            if row.get("candidate_sha256") != canonical_sha256(row):
                errors.append(f"candidate {cid}: candidate SHA mismatch")
        except (ValueError, TypeError):
            errors.append(f"candidate {cid}: noncanonical candidate content")
        if "source_index_path" in row or "source_index_sha256" in row:
            check_file(row.get("source_index_path"), row.get("source_index_sha256"), f"candidate {cid} source index")
        if len(errors) != previous_errors or sid in invalid_cohort:
            invalid_candidates.add(cid)
        packet = expected_review_inputs.get(cid)
        if not isinstance(packet, dict) or packet.get("candidate_sha256") != row.get("candidate_sha256"):
            errors.append(f"candidate {cid}: missing or mismatched expected review packet")
            invalid_candidates.add(cid)
        elif not check_file(packet.get("review_input_path"), packet.get("review_input_sha256"), f"candidate {cid} review input"):
            invalid_candidates.add(cid)
    if any(n > THRESHOLDS["max_candidates_per_question"] for n in Counter(row.get("sample_id") for row in candidates.values() if _id(row.get("sample_id"))).values()):
        errors.append("candidate mining exceeds four proposed pages per question")

    grouped: dict[str, dict[str, Mapping[str, Any]]] = {}
    review_problems: dict[tuple[str, str], list[str]] = {}
    session_owner: dict[str, str] = {}
    for row in review_rows:
        if not isinstance(row, Mapping):
            errors.append("review row must be an object")
            continue
        cid, reviewer = row.get("candidate_id"), row.get("reviewer_id")
        if not _id(cid) or cid not in candidates or reviewer not in reviewers:
            errors.append("review: unknown candidate or non-predeclared reviewer")
            continue
        grouped.setdefault(cid, {})
        if reviewer in grouped[cid]:
            errors.append(f"review {cid}: duplicate review from one reviewer")
            continue
        grouped[cid][reviewer] = row
        problems: list[str] = []
        review_problems[cid, reviewer] = problems
        if cid in invalid_candidates:
            problems.append("invalid candidate/source identity")
            continue
        candidate = candidates[cid]
        member = cohort.get(candidate.get("sample_id"), {})
        total = member.get("total_pages", 0)
        if type(total) is not int:
            total = 0
        if row.get("schema_version") != SCHEMA_VERSION or row.get("candidate_sha256") != candidate.get("candidate_sha256"):
            problems.append("schema or candidate binding mismatch")
        packet = expected_review_inputs.get(cid, {})
        if not _hash(row.get("review_input_sha256")) or row.get("review_input_sha256") != packet.get("review_input_sha256"):
            problems.append("review input SHA differs from frozen expected packet")
        if not _id(row.get("review_input_path")) or Path(row["review_input_path"]).resolve() != Path(packet["review_input_path"]).resolve():
            problems.append("review input path differs from frozen expected packet")
        session = row.get("review_session_id")
        if not _id(session):
            problems.append("missing independent session")
        elif session in session_owner and session_owner[session] != reviewer:
            errors.append(f"review {cid}: reviewers share a review session")
        else:
            session_owner[session] = reviewer
        if row.get("independence") != RUBRIC["independence"]:
            problems.append("independence not attested")
        try:
            if not start <= _utc(row.get("reviewed_at_utc")) <= decision:
                problems.append("review outside frozen decision window")
        except (ValueError, TypeError, AttributeError):
            problems.append("invalid review timestamp")
        if row.get("certification_level") not in RUBRIC["certification_level"]:
            problems.append("invalid certification level")
        judgments = row.get("judgments")
        if not isinstance(judgments, dict) or set(judgments) != set(REQUIRED_YES) | set(SUBGROUP_FIELDS) or any(not isinstance(v, str) or v not in TRI for v in judgments.values()):
            problems.append("missing or invalid tri-state judgments")
        if not isinstance(row.get("answer_repetition_class"), str) or row["answer_repetition_class"] not in REPETITION_CLASSES:
            problems.append("missing answer repetition class")
        if not isinstance(row.get("notes"), str) or not isinstance(row.get("subgroup_rationale"), str):
            problems.append("missing review rationale fields")
        anchor, context = row.get("positive_anchor_page_id"), row.get("shared_context_page_ids")
        refs = candidate.get("reference_page_ids", [])
        if not isinstance(refs, list):
            refs = []
        if not _page(anchor, total) or anchor not in refs:
            problems.append("invalid positive anchor")
            anchor = None
        if not isinstance(context, list) or any(not _page(p, total) for p in context) or len(set(context)) != len(context):
            problems.append("invalid shared context pages")
            context = []
        if anchor in context or candidate.get("candidate_page_id") in context:
            problems.append("exchange anchor/candidate overlaps shared context")
        if _relation(row.get("focus_relation")) is None:
            problems.append("missing source relation")
        canonical_focus = member.get("canonical_focus_relation")
        if canonical_focus is not None and _relation(canonical_focus) != _relation(row.get("focus_relation")):
            problems.append("focus differs from common question-only target")
        if not _witness(row.get("positive_witness"), {anchor}) or not _witness(row.get("negative_witness"), {candidate.get("candidate_page_id")}):
            problems.append("missing anchored positive/negative witness")
        viewed = row.get("viewed_pages")
        seen: set[int] = set()
        if not isinstance(viewed, list):
            problems.append("missing original-page viewing records")
        else:
            for view in viewed:
                if not isinstance(view, dict) or not _page(view.get("page_id"), total) or view.get("pdf_sha256") != member.get("pdf_sha256"):
                    problems.append("invalid viewed-page PDF binding")
                    continue
                if view["page_id"] in seen:
                    problems.append("duplicate viewed physical page")
                seen.add(view["page_id"])
                if not check_file(view.get("render_path"), view.get("render_sha256"), f"review {cid}/{reviewer} page {view['page_id']}"):
                    problems.append("missing or changed original-page render")
        required_pages = set(refs) | set(context) | {anchor, candidate.get("candidate_page_id")}
        if not required_pages <= seen:
            problems.append("not all reference/context/exchange pages inspected")

    decisions: list[dict] = []
    certified_pdf_ids: set[str] = set()
    counts = Counter()
    for cid, candidate in candidates.items():
        item = {"candidate_id": cid, "sample_id": candidate.get("sample_id"), "pdf_sha256": candidate.get("pdf_sha256"), "status": "unknown", "reasons": [], "same_answer": False, "nonlexical": False}
        reviews = grouped.get(cid, {})
        if cid in invalid_candidates:
            item["reasons"].append("invalid candidate/source identity")
        elif set(reviews) != set(reviewers):
            item["reasons"].append("two independent reviews missing")
        elif any(review_problems.get((cid, r)) for r in reviewers):
            item["reasons"] = sorted({p for r in reviewers for p in review_problems.get((cid, r), [])})
        else:
            first, second = (reviews[r] for r in reviewers)
            signature = lambda r: (
                r["certification_level"], r["positive_anchor_page_id"],
                tuple(sorted(r["shared_context_page_ids"])), _relation(r["focus_relation"]),
                tuple(r["judgments"][k] for k in REQUIRED_YES),
            )
            if signature(first) != signature(second):
                item["reasons"].append("reviewer disagreement on exchange, source relation, or certification")
            elif first["certification_level"] != "full_support_exchange":
                item["reasons"].append("not a full-support page exchange")
            elif "unknown" in (first["judgments"][k] for k in REQUIRED_YES):
                item["reasons"].append("unresolved source relationship")
            elif any(first["judgments"][k] == "no" for k in REQUIRED_YES):
                item["status"] = "rejected"
                item["reasons"] = [k for k in REQUIRED_YES if first["judgments"][k] == "no"]
            else:
                item["status"] = "certified"
                item["positive_anchor_page_id"] = first["positive_anchor_page_id"]
                item["shared_context_page_ids"] = sorted(first["shared_context_page_ids"])
                controls = _controls(candidate, first["positive_anchor_page_id"])
                item["lexical_controls"] = controls
                item["same_answer"] = all(r["judgments"][k] == "yes" for r in (first, second) for k in SUBGROUP_FIELDS[:3]) and all(_text(r["subgroup_rationale"]) for r in (first, second))
                item["nonlexical"] = controls["nonlexical_observable_requirements"] and all(r["judgments"][SUBGROUP_FIELDS[3]] == "yes" and _text(r["subgroup_rationale"]) for r in (first, second))
                counts["lexical_controls_known"] += int(controls["testable"] and controls["bm25_separates"] is not None)
                counts["bm25_separates"] += int(controls["bm25_separates"] is True)
                counts["presence_separates"] += int(controls["presence_separates"] is True)
                counts["either_cheap_control_separates"] += int(controls["bm25_separates"] is True or controls["presence_separates"] is True)
                if item["same_answer"] and any(r["answer_repetition_class"] != "ordinary" for r in (first, second)):
                    counts["same_answer_low_information"] += 1
                certified_pdf_ids.add(candidate["pdf_sha256"])
        counts[item["status"]] += 1
        counts["same_answer"] += int(item["same_answer"])
        counts["nonlexical"] += int(item["nonlexical"])
        decisions.append(item)

    gates = {
        "input_integrity": not errors,
        "cohort_question_count": 1 <= len(cohort_rows) <= THRESHOLDS["max_questions"],
        "cohort_question_cap": len(cohort_rows) <= THRESHOLDS["max_questions"],
        "cohort_pdf_count": len(pdf_ids) >= THRESHOLDS["min_cohort_pdfs"],
        "certified_pairs": counts["certified"] >= THRESHOLDS["min_certified_pairs"],
        "certified_pdfs": len(certified_pdf_ids) >= THRESHOLDS["min_certified_pdfs"],
        "same_answer_pairs": counts["same_answer"] >= THRESHOLDS["min_same_answer_pairs"],
        "nonlexical_pairs": counts["nonlexical"] >= THRESHOLDS["min_nonlexical_pairs"],
    }
    passed = all(gates.values())
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "source_relation_data_feasibility_not_QA_accuracy",
        "passed": passed,
        "status": "DATA_GATE_PASS_NEEDS_NEXT_STAGE_PROTOCOL" if passed else "DATA_GATE_FAIL_STOP",
        "thresholds": dict(THRESHOLDS),
        "window": {"started_at": started_at, "deadline_at": deadline_at, "as_of": as_of},
        "expected_reviewers": reviewers,
        "gates": gates,
        "integrity_errors": errors,
        "counts": {"cohort_questions": len(cohort), "cohort_pdfs": len(pdf_ids), "candidate_pairs": len(candidates), "review_rows": len(review_rows), "certified_pairs": counts["certified"], "certified_pdfs": len(certified_pdf_ids), "rejected_pairs": counts["rejected"], "unknown_pairs": counts["unknown"], "same_answer_pairs": counts["same_answer"], "same_answer_low_information_pairs": counts["same_answer_low_information"], "nonlexical_pairs": counts["nonlexical"]},
        "cheap_control_report": {"certified_pairs": counts["certified"], "both_controls_known_pairs": counts["lexical_controls_known"], "bm25_separates": counts["bm25_separates"], "presence_separates": counts["presence_separates"], "either_control_separates": counts["either_cheap_control_separates"], "all_certified_pairs_separated": counts["certified"] > 0 and counts["lexical_controls_known"] == counts["certified"] and counts["either_cheap_control_separates"] == counts["certified"]},
        "decisions": decisions,
        "limitations": ["Semantic certification and reviewer independence are source-review attestations, not consequences of this CPU audit.", "File SHA checks bind supplied renders to review records; ROOT independently verifies render-to-PDF page correspondence.", "ROOT must combine this source gate with the separately frozen cohort eligibility, provenance, and content-deduplication receipt.", "A passing seed-data gate establishes neither scalable training data, QA gains, novelty, nor a sufficient scientific basis for training; the next stage requires its own frozen protocol."],
    }


def _jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rubric", action="store_true")
    parser.add_argument("--cohort")
    parser.add_argument("--pairs")
    parser.add_argument("--reviews", action="append", default=[])
    parser.add_argument("--packet-manifest")
    parser.add_argument("--reviewer", action="append", default=[])
    parser.add_argument("--started-at")
    parser.add_argument("--deadline-at")
    parser.add_argument("--as-of", help="Frozen decision time, with timezone; defaults to current UTC")
    parser.add_argument("--output")
    args = parser.parse_args(argv)
    if args.rubric:
        print(json.dumps(RUBRIC, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    if not all((args.cohort, args.pairs, args.reviews, args.packet_manifest, args.started_at, args.deadline_at)):
        parser.error("--cohort --pairs --reviews --packet-manifest --reviewer (twice) --started-at --deadline-at required")
    paths = [args.cohort, args.pairs, args.packet_manifest, *args.reviews]
    packet_rows = _jsonl(args.packet_manifest)
    expected = {row["candidate_id"]: row for row in packet_rows}
    if len(expected) != len(packet_rows):
        raise ValueError("duplicate candidate in packet manifest")
    report = audit_records(_jsonl(args.cohort), _jsonl(args.pairs), [row for path in args.reviews for row in _jsonl(path)], expected_reviewers=args.reviewer, expected_review_inputs=expected, started_at=args.started_at, deadline_at=args.deadline_at, as_of=args.as_of or datetime.now(timezone.utc).isoformat())
    report["input_sha256"] = {str(Path(path).resolve()): file_sha256(path) for path in paths}
    report["audit_source_sha256"] = file_sha256(__file__)
    output = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(output)
    else:
        print(output, end="")
    return 0 if report["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
