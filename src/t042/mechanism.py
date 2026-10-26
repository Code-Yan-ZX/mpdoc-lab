"""Conservative page-note adapter for the T042 SLEUTH-inspired pilot.

This is a single-call clue/screening adaptation, not a full SLEUTH reproduction.
It follows the separation in SLEUTH section 3.3 / equation (3): image filtering
never filters the clues collected from that page.
Primary source: https://arxiv.org/html/2511.22850v1#S3.SS3

The caller supplies the physical PDF page number, original question and exactly
one corresponding image. It owns sampling, budgets, image mapping and final QA.
"""

from __future__ import annotations

import json
import re
from typing import TypedDict


PAGE_INSTRUCTIONS = {
    "B": """Read the supplied page image and write concise reading notes relevant to the supplied original question.
Use only this page. Preserve the entities, dates, scope, units, table row/column labels and figure labels needed to interpret any quoted facts or numbers. Include potentially useful partial evidence even when this page cannot answer the question by itself. State when an item is unreadable or uncertain; do not invent missing content or change the question's conditions.
Write ordinary prose or bullet notes. Do not give a final answer or decide whether the whole document is answerable. These notes will accompany the original page images for a separate final reader. Finish the page notes within the output budget.""",
    "C": """Read the supplied page image and collect concise structured clues relevant to the supplied original question. Use only this page and the supplied physical PDF page number, not a printed page number.
Preserve the entities, dates, scope, units, table row/column labels and figure labels needed to interpret quoted facts or numbers. Include potentially useful partial evidence even when this page cannot answer the question by itself. Never invent missing content or change the question's conditions.
For each clue provide four string fields:
- content: the visible fact, quotation or data, including its necessary labels and conditions;
- region: a short visible location such as a heading, table row/column or chart panel;
- insight: a brief observation directly supported by that content, or an empty string;
- rationale: a brief explanation of its relevance to the question, or an empty string. Do not provide a detailed reasoning trace.
Separately classify whether to retain the page IMAGE for the final reader:
- CR: the image clearly contains directly relevant visual evidence;
- R: the image may help, contains uncertain or partially relevant evidence, or you are unsure whether omitting it would lose useful information;
- IR: the image clearly has no relevant visual evidence. Useful plain-text clues must still be included below even when the image is IR. If relevant text or its interpretation is uncertain, use R.
All clues will be passed to the final reader regardless of the image classification. Use an empty clues array only when no relevant clue can be recorded.
Do not give a final answer or decide whether the whole document is answerable. Return exactly one complete JSON object with exactly these keys: page (the supplied physical PDF page number as an integer), relevance (CR, R or IR as a string), and clues (an array of objects, each with exactly the four string fields content, region, insight, rationale). Content and region must be nonempty strings. No markdown or extra text. Finish the JSON within the output budget.""",
}


class PageResult(TypedDict):
    notes: str
    keep_image: bool
    parse_status: str
    relevance: str | None


def _notes(page: int, body: str) -> str:
    # No arm-specific preamble, trust claim, or truncation is introduced here.
    return f"Physical PDF page {page} — reading notes:\n{body}"


def _unique_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> None:
    raise ValueError(f"non-JSON constant: {value}")


def _load_complete_json(text: str) -> object:
    candidate = text.strip()
    # A single complete code fence is a lossless formatting adaptation. Do not
    # search for embedded JSON in prose or salvage a prefix of a partial object.
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", candidate, flags=re.DOTALL)
    if fence:
        candidate = fence.group(1)
    return json.loads(
        candidate, object_pairs_hook=_unique_object, parse_constant=_reject_constant
    )


def parse_page(arm: str, text: str, page: int, finish_reason: str | None) -> PageResult:
    """Parse one page response; only complete, validated C/IR may drop an image.

    Failed or unfinished responses preserve both their entire raw text and the
    original image. A successfully parsed C response keeps every clue in notes,
    including clues from an IR image. This function never merges page responses.
    """
    if arm not in PAGE_INSTRUCTIONS:
        raise ValueError(f"unsupported page arm: {arm!r}")
    if type(page) is not int or page < 1:
        raise ValueError("page must be a positive physical PDF page integer")
    if not isinstance(text, str):
        raise TypeError("text must be the response content string")

    def fallback(status: str) -> PageResult:
        return {
            "notes": _notes(page, text),
            "keep_image": True,
            "parse_status": status,
            "relevance": None,
        }

    if finish_reason == "length":
        return fallback("length_fallback")
    if finish_reason != "stop":
        return fallback("finish_reason_fallback")
    if arm == "B":
        return fallback("plain_text" if text.strip() else "empty_text")

    try:
        payload = _load_complete_json(text)
    except (ValueError, TypeError, RecursionError):
        return fallback("invalid_json_fallback")

    if not isinstance(payload, dict) or set(payload) != {"page", "relevance", "clues"}:
        return fallback("invalid_schema_fallback")
    if type(payload["page"]) is not int or payload["page"] != page:
        return fallback("page_mismatch_fallback")
    relevance = payload["relevance"]
    clues = payload["clues"]
    if not isinstance(relevance, str) or relevance not in {"CR", "R", "IR"}:
        return fallback("invalid_schema_fallback")
    if not isinstance(clues, list):
        return fallback("invalid_schema_fallback")
    fields = {"content", "region", "insight", "rationale"}
    for clue in clues:
        if not isinstance(clue, dict) or set(clue) != fields:
            return fallback("invalid_schema_fallback")
        if any(not isinstance(value, str) for value in clue.values()):
            return fallback("invalid_schema_fallback")
        if not clue["content"].strip() or not clue["region"].strip():
            return fallback("invalid_schema_fallback")

    return {
        "notes": _notes(page, json.dumps(clues, ensure_ascii=False, indent=2)),
        "keep_image": relevance != "IR",
        "parse_status": "valid_json",
        "relevance": relevance,
    }
