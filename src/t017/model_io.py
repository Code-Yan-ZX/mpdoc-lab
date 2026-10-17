"""Shared T017 v2 selection format constraint; unchanged vision calls/decoding.

The legacy call helper still supplies all seed, decoding, logging and caching
behavior. Only selection receives vLLM's regex output constraint, in one request
and an isolated cache namespace. Neither prompt nor token budget is changed.
"""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from src.t015.run_t015 import call_model as legacy_call_model

FORMAT_VERSION = "guided_selection_v2"
SELECTION_REGEX = "<selected_pages>[0-9]+(, [0-9]+)?</selected_pages>"
STRUCTURED_OUTPUTS = {"regex": SELECTION_REGEX}


class _SelectionClient:
    """Expose the legacy helper's one SDK method and preserve its full payload."""

    def __init__(self, client: Any):
        self._client = client
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        forwarded = dict(kwargs)
        body = deepcopy(forwarded.get("extra_body") or {})
        body["structured_outputs"] = dict(STRUCTURED_OUTPUTS)
        forwarded["extra_body"] = body
        return self._client.chat.completions.create(**forwarded)


def call_model(client, model, content, stage, max_tokens, pages=None,
               image_hashes=None, cache_dir=None):
    """Match t015.call_model, with a format-only shared selection constraint."""
    if stage != "selection":
        return legacy_call_model(client, model, content, stage, max_tokens, pages,
                                 image_hashes, cache_dir=cache_dir)
    selection_cache = Path(cache_dir) / FORMAT_VERSION if cache_dir is not None else None
    raw, record = legacy_call_model(_SelectionClient(client), model, content, stage,
                                    max_tokens, pages, image_hashes, cache_dir=selection_cache)
    return raw, dict(record, structured_outputs=dict(STRUCTURED_OUTPUTS), format_version=FORMAT_VERSION)
