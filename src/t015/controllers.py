"""Comparable, label-free stopping policies for the T015 experiment.

This module performs no model calls. The experiment runner must use identical
models, decoding settings, token caps, candidate pools, and QA prompts for all
policies. ``claims`` is an independently written, HALT-inspired control; it is
not a reproduction of HALT. No function accepts answers or evidence labels.

Run the small dependency-free checks with ``python src/t015/controllers.py``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any


POLICIES = ("generic", "claims", "operator")
PROMPT_DIR = Path(__file__).with_name("prompts")
DECISION_SCHEMA = {
    "action": "answer | search | abstain",
    "next_pages": [],
    "current_support": [{"page": 1, "fact": "fact reported with this citation by QA"}],
    "coverage_complete": False,
    "unresolved_requirements": ["specific missing fact or unresolved question"],
    "remaining_risk": [{"page": 2, "reason": "how reading this page could change the decision"}],
    "rationale": "brief explanation",
    "uncertainty_reason": "none | budget_exhausted | candidate_pool_exhausted | insufficient_evidence",
}


def _page(value: Any) -> int | None:
    """Accept integer page IDs without silently truncating fractions or bools."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str) and re.fullmatch(r"\s*\d+\s*", value):
        number = int(value)
        return number if number > 0 else None
    return None


def _nonnegative_int(value: Any) -> int:
    number = _page(value)
    return number or 0


def _candidate_rows(candidates: Iterable[Any] | Mapping[Any, Any]) -> list[dict[str, Any]]:
    """Normalize (page, summary), {page, summary}, page IDs, or page->summary."""
    values = candidates.items() if isinstance(candidates, Mapping) else candidates
    rows, seen = [], set()
    for item in values:
        if isinstance(item, Mapping):
            page, summary = item.get("page"), item.get("summary", "")
        elif isinstance(item, (tuple, list)) and item:
            page, summary = item[0], item[1] if len(item) > 1 else ""
        else:
            page, summary = item, ""
        page = _page(page)
        if page is not None and page not in seen:
            rows.append({"page": page, "summary": str(summary or "")})
            seen.add(page)
    return rows


def build_prompt(
    policy: str,
    question: str,
    qa_response: str,
    visited_pages: Iterable[int],
    remaining_candidates: Iterable[Any] | Mapping[Any, Any],
    budget_left: int,
    round_no: int,
    *,
    max_rounds: int = 3,
    max_new_pages: int = 4,
    summary_chars: int = 500,
    previous_state: Mapping[str, Any] | None = None,
) -> str:
    """Build one controller prompt from prediction-time inputs only.

    Page numbers are 1-based. Candidate order is preserved for all policies and
    for deterministic fallback. Summary truncation is identical across arms.
    No answer key, answerability class, or annotated evidence is accepted.
    """
    if policy not in POLICIES:
        raise ValueError(f"Unknown controller policy {policy!r}; choose from {POLICIES}.")
    visited = [row["page"] for row in _candidate_rows(visited_pages)]
    seen = set(visited)
    candidates = _candidate_rows(remaining_candidates)
    inputs = {
        "question": str(question),
        "qa_response": str(qa_response or ""),
        "visited_pages": visited,
        "remaining_candidates": [
            {"page": row["page"], "summary": row["summary"][: max(0, summary_chars)]}
            for row in candidates if row["page"] not in seen
        ],
        "budget_left": _nonnegative_int(budget_left),
        "round_no": _nonnegative_int(round_no),
        "max_rounds": _nonnegative_int(max_rounds),
        "max_new_pages": _nonnegative_int(max_new_pages),
        "previous_state": _previous_memory(previous_state),
    }
    return (PROMPT_DIR / "common.txt").read_text(encoding="utf-8").format(
        policy=(PROMPT_DIR / f"{policy}.txt").read_text(encoding="utf-8").strip(),
        schema=json.dumps(DECISION_SCHEMA, ensure_ascii=False),
        inputs=json.dumps(inputs, ensure_ascii=False),
    )


def _previous_memory(previous: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Project decision memory onto the public schema, excluding extra labels."""
    if not isinstance(previous, Mapping):
        return None
    return {
        "action": previous.get("action") if previous.get("action") in {"answer", "search", "abstain"} else "search",
        "current_support": _evidence_rows(previous.get("current_support"), "fact"),
        "coverage_complete": previous.get("coverage_complete") is True,
        "unresolved_requirements": _strings(previous.get("unresolved_requirements")),
        "remaining_risk": _evidence_rows(previous.get("remaining_risk"), "reason"),
        "rationale": str(previous.get("rationale", ""))[:1200],
        "uncertainty_reason": str(previous.get("uncertainty_reason", "insufficient_evidence"))[:120],
    }


def _extract_object(text: str) -> dict[str, Any] | None:
    """Read fenced/prose-wrapped JSON while ignoring hidden-thought blocks.

    Walk the decoder's spans, so a nested object is not mistaken for the final
    decision. If a model emits draft and final objects, prefer the last object
    containing an action. A truncated thought block is discarded in full.
    """
    cleaned = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", text or "", flags=re.S | re.I)
    cleaned = re.sub(r"<think\b[^>]*>.*$", "", cleaned, flags=re.S | re.I)
    decoder, objects = json.JSONDecoder(), []
    pos = 0
    while True:
        start = cleaned.find("{", pos)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(cleaned, start)
        except (ValueError, TypeError):
            pos = start + 1
            continue
        if isinstance(obj, dict):
            objects.append(obj)
        pos = end
    for obj in reversed(objects):
        if "action" in obj:
            return obj
    return None


def _strings(value: Any, *, limit: int = 8) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item.strip()[:600] for item in value if isinstance(item, str) and item.strip()][:limit]


def _evidence_rows(value: Any, field: str, allowed: set[int] | None = None) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    result, seen = [], set()
    for row in value:
        if not isinstance(row, Mapping):
            continue
        page = _page(row.get("page"))
        detail = row.get(field)
        if (page is None or not isinstance(detail, str) or not detail.strip()
                or (allowed is not None and page not in allowed)):
            continue
        key = (page, detail.strip())
        if key not in seen:
            result.append({"page": page, field: detail.strip()[:600]})
            seen.add(key)
    return result


def parse_decision(
    text: str,
    remaining_pages: Iterable[Any] | Mapping[Any, Any],
    budget_left: int,
    max_new_pages: int = 4,
) -> dict[str, Any]:
    """Parse, validate, and conservatively normalize one model decision.

    Invalid/missing decisions trigger search in candidate order when possible.
    Budget exhaustion is uncertainty, never proof that a document lacks an
    answer. ``remaining_pages`` must contain unvisited pages only; a parser
    without the visited set cannot independently validate support citations.
    Returned parser_status/parser_notes are diagnostics, not model outputs.
    """
    ordered = [row["page"] for row in _candidate_rows(remaining_pages)]
    allowed = set(ordered)
    budget = _nonnegative_int(budget_left)
    limit = min(budget, _nonnegative_int(max_new_pages))
    can_search = bool(ordered and limit)
    obj = _extract_object(str(text or ""))
    notes: list[str] = []

    def fallback(reason: str, *, retained: dict[str, Any] | None = None) -> dict[str, Any]:
        decision = retained or {
            "current_support": [], "coverage_complete": False,
            "unresolved_requirements": ["The controller did not provide a valid supported stopping decision."],
            "remaining_risk": [], "rationale": "Conservative fallback after an invalid or incomplete controller decision.",
        }
        decision["action"] = "search" if can_search else "abstain"
        decision["next_pages"] = ordered[:limit] if can_search else []
        decision["coverage_complete"] = False
        decision["uncertainty_reason"] = (
            "budget_exhausted" if budget == 0
            else "candidate_pool_exhausted" if not ordered
            else "insufficient_evidence"
        )
        decision["parser_status"] = "fallback"
        decision["parser_notes"] = notes + [reason]
        return decision

    if obj is None:
        return fallback("missing_or_invalid_json")
    action = str(obj.get("action", "")).strip().lower()
    if action not in {"answer", "search", "abstain"}:
        return fallback("invalid_action")
    coverage = obj.get("coverage_complete")
    unresolved = _strings(obj.get("unresolved_requirements"))
    support = _evidence_rows(obj.get("current_support"), "fact")
    risk = _evidence_rows(obj.get("remaining_risk"), "reason", allowed)
    rationale = obj.get("rationale")
    decision = {
        "action": action,
        "next_pages": [],
        "current_support": support,
        "coverage_complete": coverage is True,
        "unresolved_requirements": unresolved,
        "remaining_risk": risk,
        "rationale": rationale.strip()[:1200] if isinstance(rationale, str) else "",
        "uncertainty_reason": "none",
    }
    # Stopping requires a complete, internally consistent schema. Do not turn
    # malformed "answer" decisions into an extra source of apparent gains.
    required_types = (
        isinstance(coverage, bool),
        isinstance(obj.get("current_support"), list),
        isinstance(obj.get("unresolved_requirements"), list),
        isinstance(obj.get("remaining_risk"), list),
        isinstance(obj.get("next_pages"), list),
        isinstance(rationale, str) and bool(rationale.strip()),
    )
    if not all(required_types):
        return fallback("incomplete_schema", retained=decision)
    if action == "answer":
        if any(not isinstance(value, str) for value in obj["unresolved_requirements"]):
            return fallback("malformed_unresolved_requirements", retained=decision)
        if any(not isinstance(row, Mapping) or _page(row.get("page")) is None
               or not isinstance(row.get("fact"), str) or not row["fact"].strip()
               for row in obj["current_support"]):
            return fallback("malformed_current_support", retained=decision)
        if len(support) != len(obj["current_support"]):
            notes.append("deduplicated_current_support")
        if len(risk) != len(obj["remaining_risk"]):
            return fallback("malformed_remaining_risk", retained=decision)
        if coverage is not True or unresolved or not support:
            return fallback("unsupported_or_inconsistent_answer", retained=decision)
        # A specific unresolved risk that remains plausible conflicts with
        # complete coverage, regardless of how persuasive the rationale is.
        if risk:
            return fallback("answer_has_unresolved_candidate_risk", retained=decision)
        if obj.get("next_pages"):
            notes.append("removed_pages_from_stopping_decision")
    elif action == "search":
        proposed, seen = [], set()
        for raw in obj.get("next_pages", []):
            page = _page(raw)
            if page not in allowed or page in seen:
                notes.append("removed_invalid_or_duplicate_page")
                continue
            proposed.append(page)
            seen.add(page)
        if not can_search:
            return fallback("search_unavailable", retained=decision)
        if not proposed:
            return fallback("no_valid_search_page", retained=decision)
        decision["next_pages"] = proposed[:limit]
        if len(proposed) > limit:
            notes.append("clipped_to_page_budget")
        decision["coverage_complete"] = False
        decision["uncertainty_reason"] = "insufficient_evidence"
    else:
        # An uncertain answerability tag never authorizes early refusal while
        # more permitted candidate pages are available to inspect.
        if can_search:
            return fallback("premature_abstention", retained=decision)
        decision["coverage_complete"] = False
        decision["uncertainty_reason"] = "budget_exhausted" if budget == 0 else (
            "candidate_pool_exhausted" if not ordered else "insufficient_evidence")
        if obj.get("next_pages"):
            notes.append("removed_pages_from_stopping_decision")
    decision["parser_status"] = "repaired" if notes else "ok"
    decision["parser_notes"] = notes
    return decision


def self_test() -> None:
    """No-model regression checks for experimental safety invariants."""
    import inspect

    search = {
        "action": "search", "next_pages": [99, 3, 3, "4", 4.5, True, -1, 5],
        "current_support": [], "coverage_complete": False,
        "unresolved_requirements": ["Need another observation."],
        "remaining_risk": [{"page": 99, "reason": "invalid"}],
        "rationale": "More evidence is required.", "uncertainty_reason": "confirmed_absent",
    }
    parsed = parse_decision(json.dumps(search), [3, 4, 5], 2)
    assert parsed["next_pages"] == [3, 4] and parsed["remaining_risk"] == []
    assert parsed["uncertainty_reason"] == "insufficient_evidence"
    parsed = parse_decision("not JSON", [4, 8], 1)
    assert parsed["action"] == "search" and parsed["next_pages"] == [4]
    assert parsed["parser_status"] == "fallback"
    parsed = parse_decision("not JSON", [4], 0)
    assert parsed["action"] == "abstain" and parsed["uncertainty_reason"] == "budget_exhausted"
    assert parse_decision(json.dumps(search), [], 2)["uncertainty_reason"] == "candidate_pool_exhausted"
    parsed = parse_decision(json.dumps(search), [3, 4], 1, max_new_pages=0)
    assert parsed["action"] == "abstain" and not parsed["next_pages"]
    search["action"] = "abstain"
    assert parse_decision(json.dumps(search), [3], 1)["action"] == "search"
    good = {
        "action": "answer", "next_pages": [],
        "current_support": [{"page": 1, "fact": "QA cites the requested value."}],
        "coverage_complete": True, "unresolved_requirements": [], "remaining_risk": [],
        "rationale": "The requested fact is directly supported.", "uncertainty_reason": "none",
    }
    wrapped = '<think>{"action":"search"}</think>\n```json\n' + json.dumps(good) + '\n```'
    assert parse_decision(wrapped, [3], 1)["action"] == "answer"
    assert parse_decision('<think>' + json.dumps(good), [3], 1)["action"] == "search"
    good["coverage_complete"] = "true"
    assert parse_decision(json.dumps(good), [3], 1)["action"] == "search"
    good["coverage_complete"] = True
    good["remaining_risk"] = [{"page": 3, "reason": "Could change the answer."}]
    assert parse_decision(json.dumps(good), [3], 1)["action"] == "search"
    good["remaining_risk"] = []
    good["current_support"] = [{"page": page, "fact": f"Fact from page {page}."} for page in range(1, 10)]
    assert len(parse_decision(json.dumps(good), [20], 1)["current_support"]) == 9
    assert parse_decision(json.dumps(good), [20], 1)["action"] == "answer"
    good["current_support"].append(dict(good["current_support"][0]))
    duplicate = parse_decision(json.dumps(good), [20], 1)
    assert duplicate["action"] == "answer" and duplicate["parser_status"] == "repaired"
    assert "deduplicated_current_support" in duplicate["parser_notes"]
    good["unresolved_requirements"] = [{"fact": "unknown"}]
    assert parse_decision(json.dumps(good), [3], 1)["action"] == "search"
    good["unresolved_requirements"] = []
    good["current_support"] = []
    assert parse_decision(json.dumps(good), [3], 1)["action"] == "search"
    assert not {"answer", "gold", "ground_truth", "evidence_pages", "answerability"}.intersection(
        inspect.signature(build_prompt).parameters)
    for policy in POLICIES:
        previous = dict(search, ground_truth="must not propagate", evidence_pages=[99])
        prompt = build_prompt(policy, "Question?", "QA", [1, 1], [(1, "visited"), (3, "next")], 1, 1,
                              previous_state=previous)
        inputs = json.loads(prompt.split("INPUT JSON:\n", 1)[1])
        assert inputs["visited_pages"] == [1] and inputs["remaining_candidates"] == [{"page": 3, "summary": "next"}]
        assert "ground_truth" not in inputs["previous_state"] and "evidence_pages" not in inputs["previous_state"]
        assert "must not propagate" not in prompt
    print("T015 controller self-tests passed.")


if __name__ == "__main__":
    self_test()
