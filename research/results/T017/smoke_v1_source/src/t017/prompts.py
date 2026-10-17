"""Frozen matched-budget prompts for T017; no benchmark labels enter here."""
from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any


FACT_SCHEMA = {
    "id": "f1", "page": 1, "statement": "one observation from this original PDF page",
    "quote": "short exact text/numbers visible on the cited page",
    "entity": "", "year": "", "metric": "", "value": "", "unit": "", "basis": "",
}
STATE_SCHEMA = {
    "facts": [FACT_SCHEMA], "constraints": [], "missing": [], "conflicts": [],
    "next_query": "a targeted search query for the next original page", "sufficient": False,
}
FINAL_SCHEMA = {
    "facts": [FACT_SCHEMA], "answer": "a concise revised answer, or empty string when revise=false",
    "revise": False, "supporting_pages": [], "reason": "why new original-page observations support a change, or why preserve",
    "missing": [], "conflicts": [], "status": "found | insufficient | budget_exhausted | document_not_provided",
    "calculation": None,
}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def grounding_prompt(policy: str, question: str, baseline: Any, pages: Sequence[int],
                     previous: Mapping[str, Any] | None, round_no: int) -> str:
    common = (
        "Inspect the attached original PDF pages for this document question. "
        "Use the attached PDF PAGE identifiers for every fact; printed page numbers may differ. "
        "Facts must come from these original images, never page summaries or the prior answer. "
        "For each fact include a short visible quote and the visible table header/footnote basis where needed. "
        "Keep only observations relevant to the question. Previous state is model-reported memory, "
        "not independently verified truth: correct or remove it when the images contradict it. "
        "A few pages without an answer do not prove document-wide absence. "
        "Report sufficient as a diagnostic; a fixed-budget experiment will continue reading. "
        "Return one complete JSON object, with no thought block, prose, or Markdown.\n"
    )
    if policy in {"constraint", "operator"}:
        method = (
            "Use question constraints to identify the next useful reading. In constraints explicitly "
            "record required entity, year or period, metric, unit, statistical basis, operation, and "
            "necessary operands and an arithmetic operation expression (use null when a field is not applicable). "
            "For each available operand record source fact IDs plus entity, year, metric, unit and basis; "
            "list the exact missing operand or condition. Check that operands share the "
            "required entity, basis and compatible units. For comparisons check the required scope, "
            "missing entries and duplicates. Flag conflicting years, bases, units or values. "
            "next_query should target the particular missing fact, header, footnote, or comparison scope.\n"
        )
    elif policy == "generic":
        method = (
            "Use ordinary iterative document reading. Summarize useful observations in facts, "
            "put any ordinary reading notes in constraints, record remaining information needs and "
            "conflicts, and suggest a useful next_query for further reading.\n"
        )
    else:
        raise ValueError(f"Unknown policy: {policy!r}")
    return common + method + "Output schema: " + _json(STATE_SCHEMA) + "\nInput: " + _json({
        "question": question, "baseline_answer": baseline, "read_pdf_pages": list(pages),
        "round": round_no, "previous_grounded_state": previous,
    })


def selection_prompt(question: str, query: str, state: Mapping[str, Any],
                     pages: Sequence[int], candidates: Sequence[Mapping[str, Any]], limit: int) -> str:
    return (
        "Choose the next original PDF pages to read for the question. Page summaries are navigation "
        "hints, not established facts. Use the original question, updated query, gaps and reported "
        "state to choose useful unread pages. Select at most " + str(limit) +
        " distinct page IDs from candidates. Return exactly one final complete "
        "<selected_pages>1, 2</selected_pages> block, with only comma-separated integer IDs inside. "
        "Do not return IDs from the already read pages.\nInput: " + _json({
            "question": question, "next_query": query, "missing": state.get("missing", []),
            "grounded_state": state, "read_pdf_pages": list(pages),
            "candidates": [{"page": row["page"], "summary": row["summary"][:500]}
                           for row in candidates[:50]],
        })
    )


def final_prompt(question: str, baseline: Any, pages: Sequence[int], new_pages: Sequence[int],
                 state: Mapping[str, Any] | None, stop_reason: str) -> str:
    """Exactly the same final-answer treatment for both experimental policies."""
    return (
        "Answer the original document question using the attached original PDF pages. "
        "The previous grounded state is model-reported memory, not independently verified truth. "
        "Recheck it against the images; facts may be corrected or added here. "
        "Every fact requires an attached PDF PAGE ID and a short visible quote; include table "
        "headers/footnotes in basis when needed. Page summaries are not facts. "
        "Preserve the baseline answer unless newly read original-page facts specifically support "
        "a revision. revise=true requires supporting_pages to cite at least one newly read page "
        "and a fact from that page explaining the revision. Explain the relevant facts and any "
        "calculation in reason. If no change is supported, set revise=false and answer=\"\"; "
        "the execution engine preserves the original baseline value exactly, so do not copy it. "
        "Use the exact revised answer text Not answerable only when an answer cannot be established. "
        "Distinguish found, insufficient, budget_exhausted, and document_not_provided: a depleted "
        "reading budget does not prove the answer is absent from the whole document. "
        "document_not_provided applies only when no document pages were supplied. "
        "For arithmetic answers you may include calculation as an object with expression (numbers, "
        "parentheses and + - * / only) and result (a JSON number). Use null or omit calculation if no "
        "arithmetic is supplied. The same numeric consistency check applies to both reading methods; "
        "do not add unsupported operands. This check does not verify operand provenance or units. "
        "Return one complete JSON object with no thought block, Markdown, or extra prose.\n"
        "Output schema: " + _json(FINAL_SCHEMA) + "\nInput: " + _json({
            "question": question, "baseline_answer": baseline, "read_pdf_pages": list(pages),
            "newly_read_pdf_pages": list(new_pages), "previous_grounded_state": state,
            "reading_stop_reason": stop_reason,
        })
    )
