"""T034: deterministic atomic-evidence binding, with a shared reader schema.

This is a constraint-selection pilot, not a trained matching head. All arms read
exactly the same candidate pool and reader-provided match assessments. The joint
arm checks an AND over requirements and provenance; it cannot recover evidence
that the shared reader never extracted or correctly assessed.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Any, Iterable

MAX_OPERANDS = 4
MAX_REQUIREMENTS = 6
MAX_CANDIDATES = 24
TYPES = {"entity", "time", "metric", "config", "unit", "scope", "other"}
STATUSES = {"true", "false", "unknown"}

READER_INSTRUCTION = r'''Read the supplied document images and question. Extract question operands and candidate atomic facts, including plausible nearby distractors. Do not answer the question. Return ONE JSON object, without prose.
Schema: {"operands":[{"id":"o1","requirements":[{"id":"r1","type":"entity|time|metric|config|unit|scope|other","value":"requested condition"}]}],"candidates":[{"id":"c1","value":"verbatim value or text span","unit":"unit or empty string","source":{"page":1,"object_id":"table_1","row_path":["row label"],"column_path":["column label"],"bbox":[0,0,100,100]},"fields":{"entity":"entity label","metric":"metric label"},"matches":[{"operand_id":"o1","requirement_id":"r1","status":"true|false|unknown","quote":"verbatim visible evidence"}]}]}
Use at most 4 operands, 6 requirements per operand, and 24 candidates. Each operand is one requested fact; comparisons/differences may need multiple operands. Requirements express all conditions needed for that fact. Use one candidate per observed atomic value/text span. Its row, column, table/figure/text identity, entity, configuration, metric, unit and scope MUST belong to that same source. Never join fields from different rows/columns into one candidate. Include alternative rows/columns when plausible; do not favor an arm. Each candidate should include one match per operand requirement when assessable. true means the candidate supports that condition, false means explicit incompatible evidence, unknown means absent/ambiguous. Distinguish total from strongly, baseline from variant, and AP from AP50/AP75. Copy evidence in quote; never invent it. A matched condition alone does not establish that all conditions bind to the same value.
source.page is the 1-based PDF page shown in the image; use only supplied pages. object_id identifies the local table, figure or text block and remains consistent on that page. row_path/column_path are arrays of visible hierarchy labels (empty for text). bbox is [x0,y0,x1,y1] in displayed-image pixels, or null if uncertain. If source is unlocatable, use {}. Fields are optional strings keyed by requirement type. Optional field_sources maps a field key to its own source locator; optional match.source supplies the evidence locator. A header may omit its irrelevant row/column path. Any supplied locator must refer to the same page/object and a compatible row/column as the value. Keep uncertain facts as unknown; never infer the whole document is unanswerable from a rejected candidate. Empty candidates is legal if no facts can be extracted.
Example: {"operands":[{"id":"o1","requirements":[{"id":"e","type":"entity","value":"Model A"},{"id":"m","type":"metric","value":"AP50"}]}],"candidates":[{"id":"c1","value":"42.0","unit":"%","source":{"page":1,"object_id":"table_1","row_path":["Model A"],"column_path":["AP50"],"bbox":null},"fields":{"entity":"Model A","metric":"AP50"},"matches":[{"operand_id":"o1","requirement_id":"e","status":"true","quote":"Model A"},{"operand_id":"o1","requirement_id":"m","status":"true","quote":"AP50"}]}]}
'''


def _string(value: Any, label: str, *, empty: bool = True) -> None:
    if not isinstance(value, str) or (not empty and not value.strip()):
        raise ValueError(f"{label} must be a {'nonempty ' if not empty else ''}string")


def _source(source: Any, label: str, allowed_pages: set[int] | None) -> None:
    if not isinstance(source, dict):
        raise ValueError(f"{label} must be an object (empty is legal)")
    if "page" in source and source["page"] is not None:
        page = source["page"]
        if isinstance(page, bool) or not isinstance(page, int) or page < 1:
            raise ValueError(f"{label}.page must be a positive integer")
        if allowed_pages is not None and page not in allowed_pages:
            raise ValueError(f"{label}.page {page} was not supplied")
    if "object_id" in source:
        _string(source["object_id"], f"{label}.object_id")
    for key in ("row_path", "column_path"):
        if key in source:
            if not isinstance(source[key], list) or not all(isinstance(x, str) for x in source[key]):
                raise ValueError(f"{label}.{key} must be an array of strings")
    bbox = source.get("bbox")
    if bbox is not None:
        if not isinstance(bbox, list) or len(bbox) != 4 or any(
            isinstance(x, bool) or not isinstance(x, (int, float)) or not float('-inf') < x < float('inf')
            for x in bbox
        ) or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError(f"{label}.bbox must be null or a finite nonempty [x0,y0,x1,y1]")


def validate_extraction(obj: Any, allowed_pages: Iterable[int] | None = None) -> dict:
    """Check syntax/types/references without repairing semantics or dropping facts.

    Duplicate candidate IDs are deliberately retained here: selection certificates
    quarantine ambiguity. Operand/requirement IDs must be unique to define queries.
    Empty/missing locators and missing match assessments are valid uncertainty.
    """
    pages = None if allowed_pages is None else set(allowed_pages)
    if not isinstance(obj, dict):
        raise ValueError("extraction must be a JSON object")
    operands, candidates = obj.get("operands"), obj.get("candidates")
    if not isinstance(operands, list) or not 1 <= len(operands) <= MAX_OPERANDS:
        raise ValueError(f"operands must contain 1..{MAX_OPERANDS} items")
    if not isinstance(candidates, list) or len(candidates) > MAX_CANDIDATES:
        raise ValueError(f"candidates must contain 0..{MAX_CANDIDATES} items")
    requirements = {}
    for operand in operands:
        if not isinstance(operand, dict):
            raise ValueError("operand must be an object")
        oid = operand.get("id")
        _string(oid, "operand.id", empty=False)
        if oid in requirements:
            raise ValueError(f"duplicate operand id: {oid}")
        reqs = operand.get("requirements")
        if not isinstance(reqs, list) or not 1 <= len(reqs) <= MAX_REQUIREMENTS:
            raise ValueError(f"operand {oid}: requirements must contain 1..{MAX_REQUIREMENTS} items")
        rids = set()
        for req in reqs:
            if not isinstance(req, dict):
                raise ValueError("requirement must be an object")
            rid = req.get("id")
            _string(rid, "requirement.id", empty=False)
            if rid in rids:
                raise ValueError(f"duplicate requirement id: {oid}/{rid}")
            rids.add(rid)
            _string(req.get("type"), "requirement.type", empty=False)
            if len(req["type"]) > 64:
                raise ValueError("requirement.type must contain at most 64 characters")
            _string(req.get("value"), "requirement.value", empty=False)
        requirements[oid] = rids
    for i, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            raise ValueError("candidate must be an object")
        _string(candidate.get("id"), "candidate.id", empty=False)
        _string(candidate.get("value"), "candidate.value")
        _string(candidate.get("unit", ""), "candidate.unit")
        _source(candidate.get("source", {}), f"candidate[{i}].source", pages)
        fields = candidate.get("fields", {})
        if not isinstance(fields, dict) or any(not isinstance(k, str) or not isinstance(v, str) for k, v in fields.items()):
            raise ValueError("candidate.fields must map strings to strings")
        field_sources = candidate.get("field_sources", {})
        if not isinstance(field_sources, dict):
            raise ValueError("candidate.field_sources must be an object")
        for name, source in field_sources.items():
            _string(name, "field_sources key")
            _source(source, f"candidate[{i}].field_sources[{name}]", pages)
        matches = candidate.get("matches", [])
        if not isinstance(matches, list):
            raise ValueError("candidate.matches must be an array")
        for match in matches:
            if not isinstance(match, dict):
                raise ValueError("match must be an object")
            oid, rid = match.get("operand_id"), match.get("requirement_id")
            if oid not in requirements or rid not in requirements[oid]:
                raise ValueError(f"match refers to nonexistent requirement: {oid}/{rid}")
            if match.get("status") not in STATUSES:
                raise ValueError("match.status must be true, false or unknown (JSON strings)")
            _string(match.get("quote", ""), "match.quote")
            if "source" in match:
                _source(match["source"], f"candidate[{i}].match.source", pages)
    return obj


def parse_extraction(text: str, allowed_pages: Iterable[int] | None = None) -> dict:
    """Parse a fenced object or the first object; never repair truncated JSON/retry."""
    if not isinstance(text, str):
        raise ValueError("reader output must be text")
    stripped = text.strip()
    if stripped.startswith("```"):
        fence = re.fullmatch(r"```(?:json)?\s*\n?([\s\S]*?)\n?```", stripped, re.IGNORECASE)
        if not fence:
            raise ValueError("reader output has an incomplete or multiple code fence")
        stripped = fence.group(1).strip()
    start = stripped.find("{")
    if start < 0:
        raise ValueError("reader output contains no JSON object")
    try:
        obj, _ = json.JSONDecoder().raw_decode(stripped[start:])
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid reader JSON: {error.msg}") from error
    return validate_extraction(obj, allowed_pages)


def _norm(value: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).casefold()).strip()


def _located(source: dict) -> bool:
    return bool(source.get("page") and source.get("object_id", "").strip())


def _compatible_path(first: list, second: list) -> bool:
    # Header provenance can carry a shorter hierarchy than the value cell.
    a, b = tuple(_norm(x) for x in first), tuple(_norm(x) for x in second)
    if not a or not b:
        return True
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    return any(longer[i:i + len(shorter)] == shorter for i in range(len(longer) - len(shorter) + 1))


def _source_conflicts(atom: dict, evidence: dict) -> list[str]:
    reasons = []
    for key in ("page", "object_id"):
        if atom.get(key) is not None and evidence.get(key) is not None and atom.get(key) != evidence.get(key):
            reasons.append(f"different_{key}")
    for key in ("row_path", "column_path"):
        if not _compatible_path(atom.get(key, []), evidence.get(key, [])):
            reasons.append(f"different_{key}")
    return reasons


def _anchor(candidate: dict) -> str | None:
    source = candidate.get("source", {})
    if not _located(source):
        return None
    anchor = {key: source.get(key) for key in ("page", "object_id", "row_path", "column_path")}
    if not source.get("row_path") and not source.get("column_path"):
        # A prose block/figure can contain many values: only bbox identifies a cell.
        if not source.get("bbox"):
            return None
        anchor["bbox"] = source["bbox"]
    return json.dumps(anchor, sort_keys=True, ensure_ascii=False)


def _candidate_identity(candidate: dict) -> str:
    return json.dumps({k: v for k, v in candidate.items() if k != "id"}, sort_keys=True, ensure_ascii=False)


def _assess(candidate: dict, operand: dict, issues: list[str]) -> dict:
    source = candidate.get("source", {})
    source_conflicts = []
    for name, provenance in candidate.get("field_sources", {}).items():
        source_conflicts.extend(f"field:{name}:{reason}" for reason in _source_conflicts(source, provenance))
    by_req = defaultdict(list)
    for match in candidate.get("matches", []):
        if match["operand_id"] == operand["id"]:
            by_req[match["requirement_id"]].append(match)
    checks = []
    for requirement in operand["requirements"]:
        matches = by_req[requirement["id"]]
        reasons = []
        if not matches:
            status = "unknown"
            reasons.append("missing_match")
        elif len(matches) > 1:
            statuses = {match["status"] for match in matches}
            status = "false" if "false" in statuses else "unknown"
            reasons.append("duplicate_match")
        else:
            match = matches[0]
            status = match["status"]
            if status == "true" and not match.get("quote", "").strip():
                status = "unknown"
                reasons.append("missing_quote")
        for match in matches:
            for reason in _source_conflicts(source, match.get("source", {})):
                source_conflicts.append(f"match:{requirement['id']}:{reason}")
        checks.append({"requirement_id": requirement["id"], "type": requirement["type"],
                       "value": requirement["value"], "status": status,
                       "quotes": [m.get("quote", "") for m in matches], "reasons": reasons})
    statuses = [check["status"] for check in checks]
    # I intentionally treats each condition as a soft independent score. J uses
    # a conjunction and hard provenance constraints over one atomic candidate.
    score = statuses.count("true") - statuses.count("false")
    hard = list(issues) + source_conflicts
    if "false" in statuses:
        hard.append("explicit_condition_mismatch")
    unknown = []
    if "unknown" in statuses:
        unknown.append("incomplete_condition_support")
    if not _located(source):
        unknown.append("unlocated_source")
    return {"candidate_id": candidate["id"], "checks": checks,
            "independent_score": score, "source": copy.deepcopy(source),
            "hard_rejections": sorted(set(hard)), "unknown_reasons": unknown,
            "joint_state": "rejected" if hard else "unknown" if unknown else "supported"}


def select_evidence(extraction: dict, arm: str = "J") -> dict:
    """Select U (all), I (soft independent match), or J (joint constraints).

    Stable extraction order resolves score ties. Unknown candidates remain in the
    original pool and in fallback_ids; the result never asserts answerability.
    J chooses one supported atomic candidate per operand, or all non-rejected
    unknown candidates as fallbacks. Rejected candidates are still inspectable.
    """
    validate_extraction(extraction)
    arm = arm.upper()
    if arm not in {"U", "I", "J"}:
        raise ValueError("arm must be U, I or J")
    candidates = extraction["candidates"]
    id_counts = Counter(candidate["id"] for candidate in candidates)
    anchors = defaultdict(set)
    for candidate in candidates:
        anchor = _anchor(candidate)
        if anchor:
            anchors[anchor].add((_norm(candidate["value"]), _norm(candidate.get("unit", ""))))
    canonical = {}
    issues_by_index = []
    aliases = {}
    for candidate in candidates:
        issues = []
        cid = candidate["id"]
        if id_counts[cid] > 1:
            issues.append("duplicate_candidate_id")
        anchor = _anchor(candidate)
        if anchor and len(anchors[anchor]) > 1:
            issues.append("conflicting_values_at_source")
        identity = _candidate_identity(candidate)
        if identity in canonical:
            issues.append("duplicate_candidate_fact")
            aliases[cid] = canonical[identity]
        else:
            canonical[identity] = cid
        issues_by_index.append(issues)
    result = {"schema_version": "t034.binding.v1", "arm": arm,
              "method": {"U": "unfiltered", "I": "independent_soft_score",
                         "J": "atomic_joint_constraints"}[arm],
              "candidate_pool_sha256": hashlib.sha256(json.dumps(candidates, sort_keys=True,
                    ensure_ascii=False, separators=(",", ":")).encode()).hexdigest(),
              "candidates": copy.deepcopy(candidates), "candidate_aliases": aliases,
              "operands": [], "selected_ids": [], "fallback_ids": [],
              "answerability": "not_determined", "trained_matcher": False}
    for operand in extraction["operands"]:
        assessments = [_assess(candidate, operand, issues) for candidate, issues
                       in zip(candidates, issues_by_index)]
        selected, fallback = [], []
        if arm == "U":
            selected = list(dict.fromkeys(candidate["id"] for candidate in candidates))
        elif arm == "I":
            if assessments:
                best = max(range(len(assessments)), key=lambda i: assessments[i]["independent_score"])
                selected = [assessments[best]["candidate_id"]]
            fallback = list(dict.fromkeys(a["candidate_id"] for a in assessments
                                         if a["joint_state"] == "unknown" and a["candidate_id"] not in selected))
        else:
            supported = [a for a in assessments if a["joint_state"] == "supported"]
            if supported:
                selected = [supported[0]["candidate_id"]]
            fallback = list(dict.fromkeys(a["candidate_id"] for a in assessments if a["joint_state"] == "unknown"))
        result["operands"].append({"operand_id": operand["id"], "selected_ids": selected,
             "fallback_ids": fallback, "state": "selected" if selected else "unknown",
             "certificate": assessments})
        result["selected_ids"].extend(cid for cid in selected if cid not in result["selected_ids"])
        result["fallback_ids"].extend(cid for cid in fallback if cid not in result["fallback_ids"])
    return result
