"""Deterministic, CPU-only page selection for the T037 navigation pilot.

The model emits only ``overview``, ``pages[{page_id,relevance}]`` and
``units[{unit_id,r,c}]``. Every expected ID must occur exactly once. Source
text, PDF page anchors and extraction validity come exclusively from the
authoritative ``source_index`` passed to :func:`parse_shared_scores`.

B ranks independent source page relevance. C and D use the identical MMR
base, greedy solver, coverage denominator and source-unit clusters. Only
the cluster weights differ: max(r) in C versus max(r * (1-c)) in D. Both
require a valid source anchor and numeric r/c; null means unknown, never
"omitted" or "retained". A clue covered on any selected page earns no
further coverage reward. Near duplicates also require the same ordered
normalized numeric-literal sequence: changed years/values and swapped
numeric order cannot be erased by a high word-set overlap. This remains
a lexical heuristic, not a semantic equivalence proof. No answers,
evidence labels or model calls occur in this module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re
from typing import Any, Mapping, Sequence
import unicodedata


SCHEMA_VERSION = "t037.shared_scores.v1"


class ScoreValidationError(ValueError):
    """Malformed or incomplete public scoring/anchor data; never retry here."""


@dataclass(frozen=True)
class SelectorConfig:
    page_budget: int = 8
    mmr_relevance_weight: float = 0.7
    coverage_weight: float = 0.3
    duplicate_threshold: float = 0.9

    def __post_init__(self):
        if type(self.page_budget) is not int or self.page_budget < 0:
            raise ValueError("page_budget must be a nonnegative integer")
        _number(self.mmr_relevance_weight, "mmr_relevance_weight")
        _number(self.coverage_weight, "coverage_weight")
        _number(self.duplicate_threshold, "duplicate_threshold")
        if self.duplicate_threshold <= 0:
            raise ValueError("duplicate_threshold must be greater than zero")


@dataclass(frozen=True)
class SourceUnit:
    unit_id: str
    page_id: int
    text: str
    bbox: tuple[float, float, float, float] | None
    source_valid: bool | None
    r: float | None
    c: float | None

    @property
    def source_eligible(self) -> bool:
        return self.source_valid is True and self.bbox is not None and bool(self.text.strip())

    @property
    def coverage_eligible(self) -> bool:
        return self.source_eligible and self.r is not None and self.c is not None


@dataclass(frozen=True)
class SharedScores:
    question_id: str
    overview: str
    page_relevance: tuple[tuple[int, float | None], ...]
    units: tuple[SourceUnit, ...]
    page_similarities: tuple[tuple[int, int, float], ...]
    scoring_sha256: str
    source_index_sha256: str


@dataclass(frozen=True)
class SelectionResult:
    arm: str
    selected_page_ids: tuple[int, ...]
    audit: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"arm": self.arm, "selected_page_ids": list(self.selected_page_ids),
                "audit": self.audit}


def _number(value: Any, label: str, *, nullable: bool = False) -> float | None:
    if value is None and nullable:
        return None
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ScoreValidationError(f"{label} must be a finite number in [0,1]"
                                   + (" or null" if nullable else ""))
    return float(value)


def _page_id(value: Any, label: str) -> int:
    if type(value) is not int or value < 1:
        raise ScoreValidationError(f"{label} must be a positive, one-based integer")
    return value


def _object(value: Any, keys: set[str], label: str) -> dict:
    if isinstance(value, dict) and any(not isinstance(key, str) for key in value):
        raise ScoreValidationError(f"{label} object keys must be strings")
    if not isinstance(value, dict) or set(value) != keys:
        got = set(value) if isinstance(value, dict) else set()
        raise ScoreValidationError(f"{label} expected keys {sorted(keys)}; "
                                   f"missing={sorted(keys-got)}, extra={sorted(got-keys)}")
    return value


def _no_duplicate_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ScoreValidationError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ScoreValidationError(f"non-finite JSON constant: {value}")


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _tokens(text: str) -> frozenset[str]:
    """Frozen Unicode word-set tokenizer; multiplicity cannot add coverage."""
    return frozenset(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def _numeric_signature(text: str) -> tuple[str, ...]:
    """Ordered exact numeric literals after NFKC and Unicode-minus folding.

    Preserve signs, decimal/group separators, exponents, percent markers
    and multiplicity without inferring numeric values or locale. Ignore
    only whitespace within a signed/percent literal. Order is essential:
    ``revenue 10 profit 20`` and ``revenue 20 profit 10`` must differ.
    Numeric characters embedded in labels are conservatively retained.
    """
    normalized = unicodedata.normalize("NFKC", text).replace("\N{MINUS SIGN}", "-")
    pattern = r"[+-]?\s*(?:\d+(?:[.,]\d+)*|[.,]\d+)(?:[eE][+-]?\d+)?(?:\s*[%‰])?"
    return tuple(re.sub(r"\s+", "", match.group()) for match in re.finditer(pattern, normalized))


def _jaccard(left: frozenset[str], right: frozenset[str]) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 0.0


def parse_shared_scores(
    payload: str | dict,
    *,
    source_index: Mapping[str, Mapping[str, Any]],
    question_id: str,
    candidate_page_ids: Sequence[int],
) -> SharedScores:
    """Validate one complete shared navigation output and join trusted anchors.

    Each source-index value has ``unit_id,page_id,text,bbox,source_valid``.
    Extra source metadata is ignored; extra *model* fields are rejected.
    ``source_valid`` is true, false, or null. A true anchor requires nonempty
    source text and a finite positive-area, nonnegative PDF-coordinate bbox.
    False/unknown anchors remain visible in audit but cannot cover a clue.
    """
    if not isinstance(question_id, str) or not question_id:
        raise ScoreValidationError("question_id must be a nonempty string")
    if not isinstance(candidate_page_ids, (list, tuple)):
        raise ScoreValidationError("candidate_page_ids must be a list or tuple")
    expected_pages = [_page_id(p, "candidate_page_id") for p in candidate_page_ids]
    if not expected_pages or len(expected_pages) != len(set(expected_pages)):
        raise ScoreValidationError("candidate_page_ids must be nonempty and unique")
    expected_pages = set(expected_pages)
    if not isinstance(source_index, Mapping):
        raise ScoreValidationError("source_index must map unit IDs to authoritative source anchors")
    if any(not isinstance(key, str) or not key for key in source_index):
        raise ScoreValidationError("source_index keys must be nonempty strings")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload, object_pairs_hook=_no_duplicate_keys,
                                 parse_constant=_reject_constant)
        except (json.JSONDecodeError, TypeError) as exc:
            raise ScoreValidationError(f"invalid score JSON: {exc}") from exc
    payload = _object(payload, {"overview", "pages", "units"}, "scores")
    if not isinstance(payload["overview"], str):
        raise ScoreValidationError("overview must be a string")
    if not isinstance(payload["pages"], list) or not isinstance(payload["units"], list):
        raise ScoreValidationError("pages and units must be arrays")

    page_scores = {}
    for index, raw in enumerate(payload["pages"]):
        row = _object(raw, {"page_id", "relevance"}, f"pages[{index}]")
        page = _page_id(row["page_id"], f"pages[{index}].page_id")
        if page not in expected_pages or page in page_scores:
            raise ScoreValidationError(f"unknown or repeated page_id: {page}")
        page_scores[page] = _number(row["relevance"], f"page {page} relevance", nullable=True)
    if set(page_scores) != expected_pages:
        raise ScoreValidationError(f"missing scored pages: {sorted(expected_pages-set(page_scores))}")

    unit_scores = {}
    for index, raw in enumerate(payload["units"]):
        row = _object(raw, {"unit_id", "r", "c"}, f"units[{index}]")
        unit_id = row["unit_id"]
        if not isinstance(unit_id, str) or not unit_id:
            raise ScoreValidationError("unit_id must be a nonempty string")
        if unit_id not in source_index or unit_id in unit_scores:
            raise ScoreValidationError(f"unknown or repeated unit_id: {unit_id}")
        unit_scores[unit_id] = (_number(row["r"], f"unit {unit_id} r", nullable=True),
                                _number(row["c"], f"unit {unit_id} c", nullable=True))
    if set(unit_scores) != set(source_index):
        raise ScoreValidationError(f"missing scored units: {sorted(set(source_index)-set(unit_scores))}")

    units = []
    for unit_id, source in sorted(source_index.items()):
        if not isinstance(unit_id, str) or not unit_id or not isinstance(source, Mapping):
            raise ScoreValidationError("source_index keys must be nonempty strings with object anchors")
        required = {"unit_id", "page_id", "text", "bbox", "source_valid"}
        if not required <= set(source) or source["unit_id"] != unit_id:
            raise ScoreValidationError(f"source {unit_id} missing required anchor fields or ID mismatch")
        page = _page_id(source["page_id"], f"source {unit_id} page_id")
        if page not in expected_pages:
            raise ScoreValidationError(f"source {unit_id} page is outside the candidate pool")
        text = source["text"]
        valid = source["source_valid"]
        if not isinstance(text, str) or (valid is not None and type(valid) is not bool):
            raise ScoreValidationError(f"source {unit_id} text/validity has invalid type")
        bbox = source["bbox"]
        if bbox is not None:
            if (not isinstance(bbox, (list, tuple)) or len(bbox) != 4
                    or any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in bbox)
                    or not (bbox[0] < bbox[2] and bbox[1] < bbox[3])):
                raise ScoreValidationError(f"source {unit_id} bbox must be a finite positive-area rectangle")
            bbox = tuple(float(v) for v in bbox)
        if valid is True and (bbox is None or not text.strip() or not _tokens(text)):
            raise ScoreValidationError(f"source {unit_id} valid anchor requires text and bbox")
        r, c = unit_scores[unit_id]
        units.append(SourceUnit(unit_id, page, text, bbox, valid, r, c))

    page_tokens = {page: frozenset().union(*(_tokens(unit.text) for unit in units
                                           if unit.page_id == page and unit.source_eligible))
                   for page in expected_pages}
    pages = sorted(expected_pages)
    similarities = tuple((left, right, _jaccard(page_tokens[left], page_tokens[right]))
                         for pos, left in enumerate(pages) for right in pages[pos+1:])
    normalized_source = [{key: getattr(unit, key) for key in
                          ("unit_id", "page_id", "text", "bbox", "source_valid")} for unit in units]
    canonical_score = {"overview": payload["overview"],
                       "pages": [{"page_id": p, "relevance": page_scores[p]} for p in pages],
                       "units": [{"unit_id": u.unit_id, "r": u.r, "c": u.c} for u in units]}
    return SharedScores(question_id, payload["overview"], tuple(sorted(page_scores.items())),
                        tuple(units), similarities, _digest(canonical_score), _digest(normalized_source))


def _clusters(scores: SharedScores, threshold: float) -> list[dict[str, Any]]:
    """Jaccard components with identical ordered numeric literals, all sorted."""
    units = [unit for unit in scores.units if unit.coverage_eligible]
    parent = list(range(len(units)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    tokens = [_tokens(unit.text) for unit in units]
    numeric = [_numeric_signature(unit.text) for unit in units]
    for left in range(len(units)):
        for right in range(left + 1, len(units)):
            if numeric[left] == numeric[right] and _jaccard(tokens[left], tokens[right]) >= threshold:
                a, b = root(left), root(right)
                parent[max(a, b)] = min(a, b)
    groups: dict[int, list[SourceUnit]] = {}
    for index, unit in enumerate(units):
        groups.setdefault(root(index), []).append(unit)
    return [{"cluster_id": members[0].unit_id,
             "unit_ids": [unit.unit_id for unit in members],
             "page_ids": sorted({unit.page_id for unit in members}),
             "numeric_literal_signature": list(_numeric_signature(members[0].text)),
             "ordinary_weight": max(unit.r for unit in members),
             "omission_weight": max(unit.r * (1.0 - unit.c) for unit in members)}
            for members in groups.values()]


def select_pages(scores: SharedScores, arm: str,
                 config: SelectorConfig = SelectorConfig()) -> SelectionResult:
    """Select at most the cap, breaking every exact tie by ascending PDF page.

    For C/D at step t: alpha*relevance - (1-alpha)*max_similarity
    + lambda*sum(new cluster weights)/N. N is max(1, the largest number
    of jointly eligible deduplicated clusters on any candidate page),
    and is identical for C and D. All
    available slots are used; a negative objective does not trigger an
    arm-specific early stop. Pages with unknown relevance are excluded.
    Reader page order must independently be the fixed ascending PDF order.
    """
    if arm not in {"B", "C", "D"}:
        raise ValueError("arm must be B, C or D")
    if not isinstance(scores, SharedScores) or not isinstance(config, SelectorConfig):
        raise TypeError("select_pages requires parsed SharedScores and SelectorConfig")
    clusters = _clusters(scores, config.duplicate_threshold)
    weight_key = "omission_weight" if arm == "D" else "ordinary_weight"
    cluster_by_id = {cluster["cluster_id"]: cluster for cluster in clusters}
    coverage_by_page = {page: {cluster["cluster_id"] for cluster in clusters
                              if page in cluster["page_ids"]} for page, _ in scores.page_relevance}
    denominator = max(1, max((len(ids) for ids in coverage_by_page.values()), default=0))
    similarities = {(left, right): value for left, right, value in scores.page_similarities}
    relevance = dict(scores.page_relevance)
    remaining = {page for page, value in scores.page_relevance if value is not None}
    selected: list[int] = []
    covered: set[str] = set()
    steps = []
    for step in range(min(config.page_budget, len(remaining))):
        candidates = []
        for page in sorted(remaining):
            redundancy = max((similarities.get(tuple(sorted((page, prior))), 0.0)
                              for prior in selected), default=0.0)
            new = sorted(coverage_by_page[page] - covered)
            gain = math.fsum(cluster_by_id[cid][weight_key] for cid in new)
            gain /= denominator
            mmr = (config.mmr_relevance_weight * relevance[page]
                   - (1.0-config.mmr_relevance_weight) * redundancy)
            objective = relevance[page] if arm == "B" else mmr + config.coverage_weight * gain
            candidates.append({"page_id": page, "relevance": relevance[page],
                               "redundancy": redundancy, "mmr_base": mmr,
                               "marginal_coverage": gain, "new_cluster_ids": new,
                               "objective": objective})
        winner = min(candidates, key=lambda row: (-row["objective"], row["page_id"]))
        page = winner["page_id"]
        selected.append(page)
        remaining.remove(page)
        covered.update(coverage_by_page[page])
        steps.append({"step": step + 1, "selected_page_id": page,
                      "candidates": candidates, "covered_cluster_ids": sorted(covered)})

    excluded_units = []
    for unit in scores.units:
        reasons = []
        if not unit.source_eligible:
            reasons.append("source_anchor_invalid_or_unknown")
        if unit.r is None:
            reasons.append("relevance_unknown")
        if unit.c is None:
            reasons.append("summary_retention_unknown")
        if reasons:
            excluded_units.append({"unit_id": unit.unit_id, "reasons": reasons})
    audit = {"schema_version": SCHEMA_VERSION, "question_id": scores.question_id,
             "config": asdict(config), "scoring_sha256": scores.scoring_sha256,
             "source_index_sha256": scores.source_index_sha256,
             "similarity": "source_unicode_word_set_jaccard_v1",
             "deduplication": "connected_components_token_jaccard_numeric_order_v2",
             "deduplication_numeric_guard": "identical_ordered_nfkc_numeric_literals_v1",
             "numeric_guard_note": "Signs, separators, exponents, percent and source order are preserved; "
                                   "Unicode minus and internal whitespace normalize; no locale/value conversion.",
             "tie_break": "ascending_page_id", "coverage_denominator": denominator,
             "coverage_denominator_rule": "max(1,max_candidate_page_cluster_count)",
             "coverage_weight_field": weight_key if arm in {"C", "D"} else None,
             "clusters": clusters, "excluded_units": excluded_units,
             "excluded_page_ids": [page for page, value in scores.page_relevance if value is None],
             "steps": steps, "final_covered_cluster_ids": sorted(covered),
             "reader_page_order": sorted(selected)}
    return SelectionResult(arm, tuple(selected), audit)
