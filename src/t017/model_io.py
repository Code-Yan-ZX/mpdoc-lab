"""Shared T017 v3 output contracts; unchanged prompts, budgets and decoding.

The legacy call helper still supplies all seed, decoding, logging and caching
behavior. Selection is constrained to the displayed candidate IDs. Grounding
and final have the original minimal JSON field contracts and attached page IDs.
These are structural constraints, never independent factual verification.
"""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from src.t015.run_t015 import call_model as legacy_call_model

FORMAT_VERSION = "structured_v3"


def _prompt(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list) and content and isinstance(content[0], dict) and isinstance(content[0].get("text"), str):
        return content[0]["text"]
    raise ValueError("Structured call must have the original prompt as its first text content")


def _page_ids(pages) -> list[int]:
    result = []
    for page in pages or []:
        if type(page) is not int or page < 1:
            raise ValueError("Attached PDF page IDs must be positive integers")
        if page not in result:
            result.append(page)
    return result


def _page_schema(pages: list[int]) -> dict:
    result = {"type": "integer"}
    if pages:
        result["enum"] = sorted(pages)
    return result


def _fact_schema(pages: list[int]) -> dict:
    result = {"type": "array", "items": {"type": "object", "properties": {
        "page": _page_schema(pages), "quote": {"type": "string"}, "statement": {"type": "string"}},
        "required": ["page", "quote", "statement"], "additionalProperties": True}}
    if not pages:
        result["maxItems"] = 0
    return result


def structured_outputs_for(content, stage, pages=None) -> dict | None:
    """Build the common structural contract using prediction-time inputs only."""
    if stage == "selection":
        prompt = _prompt(content)
        if "\nInput: " not in prompt:
            raise ValueError("Selection prompt has no final Input JSON")
        inputs = json.loads(prompt.rsplit("\nInput: ", 1)[1])
        candidates = inputs.get("candidates")
        if not isinstance(candidates, list):
            raise ValueError("Selection prompt has no candidate list")
        candidate_pages = _page_ids([row["page"] for row in candidates])
        if not candidate_pages:
            raise ValueError("Selection requires at least one displayed unread candidate")
        alternatives = "(?:" + "|".join(str(page) for page in candidate_pages) + ")"
        return {"regex": "<selected_pages>" + alternatives + "(?:, " + alternatives + ")?</selected_pages>"}
    if stage not in {"grounding", "final"}:
        return None
    attached = _page_ids(pages)
    properties = {"facts": _fact_schema(attached), "missing": {"type": "array"}, "conflicts": {"type": "array"}}
    if stage == "grounding":
        properties.update(constraints={"type": "array"}, next_query={"type": "string"}, sufficient={"type": "boolean"})
    else:
        supporting = {"type": "array", "items": _page_schema(attached)}
        if not attached:
            supporting["maxItems"] = 0
        properties.update(answer={"type": "string"}, revise={"type": "boolean"},
            supporting_pages=supporting, reason={"type": "string"},
            status={"type": "string", "enum": ["found", "insufficient", "budget_exhausted", "document_not_provided"]})
    return {"json": {"type": "object", "properties": properties, "required": list(properties), "additionalProperties": True}}


class _StructuredClient:
    """Expose the legacy helper's one SDK method and preserve its full payload."""

    def __init__(self, client: Any, structured_outputs: dict):
        self._client = client
        self._structured_outputs = structured_outputs
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        forwarded = dict(kwargs)
        body = deepcopy(forwarded.get("extra_body") or {})
        body["structured_outputs"] = deepcopy(self._structured_outputs)
        forwarded["extra_body"] = body
        return self._client.chat.completions.create(**forwarded)


def call_model(client, model, content, stage, max_tokens, pages=None,
               image_hashes=None, cache_dir=None):
    """Match t015.call_model, with shared one-request structural constraints."""
    structured = structured_outputs_for(content, stage, pages)
    if structured is None:
        return legacy_call_model(client, model, content, stage, max_tokens, pages,
                                 image_hashes, cache_dir=cache_dir)
    structured_cache = Path(cache_dir) / FORMAT_VERSION if cache_dir is not None else None
    raw, record = legacy_call_model(_StructuredClient(client, structured), model, content, stage,
                                    max_tokens, pages, image_hashes, cache_dir=structured_cache)
    return raw, dict(record, structured_outputs=deepcopy(structured), format_version=FORMAT_VERSION)
