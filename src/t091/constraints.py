"""Zero-read structural signals: value type, percent/count, totals, grouping."""

from collections import Counter
import re

import pymupdf

from src.t091 import identify

PERCENT_ROLE = re.compile(r"%|percent|percentage|rate|proportion", re.IGNORECASE)
COUNT_ROLE = re.compile(r"\b(n|count|frequency|number|no\.?|cases|participants|patients)\b", re.IGNORECASE)
CONTINUOUS_ROLE = re.compile(r"\b(mean|sd|median|iqr|or|hr|rr|p|score|value|estimate|coefficient)\b", re.IGNORECASE)
TOTAL_LABEL = {"total", "totals", "overall", "sum", "all"}
INTEGER = re.compile(r"^[+-]?\d+$")
DECIMAL = re.compile(r"^[+-]?\d*\.\d+$")


def role_kind(role):
    if PERCENT_ROLE.search(role):
        return "percent"
    if COUNT_ROLE.search(role):
        return "count"
    if CONTINUOUS_ROLE.search(role):
        return "continuous"
    return "unknown"


def value_kind(cell):
    value = cell.get("value")
    if not isinstance(value, list) or not value:
        return "other"
    text = value[0]
    percent = bool(value[1]) if len(value) > 1 else False
    if "%" in text or percent:
        return "percent"
    if INTEGER.match(text.replace(",", "")):
        return "integer"
    if DECIMAL.match(text.replace(",", "")):
        return "decimal"
    return "other"


def compatible(role, cell):
    kind = role_kind(role)
    value = value_kind(cell)
    if kind == "percent":
        return value == "percent"
    if kind == "count":
        return value in ("integer", "decimal")
    if kind == "continuous":
        return value in ("integer", "decimal", "percent")
    return True


def table_signals(doc):
    words = Counter()
    with pymupdf.open(doc["case"]["pdf"]) as document:
        for part in doc["parts"]:
            view = doc["groups"][part][0]
            page = document[view["page"] - 1]
            bounds = pymupdf.Rect(view.get("part_bbox") or view["read_bbox"])
            for word in page.get_text("words"):
                if bounds.x0 - 1 <= word[0] and word[2] <= bounds.x1 + 1 and bounds.y0 - 1 <= word[1] and word[3] <= bounds.y1 + 1:
                    words[word[4].casefold()] += 1
    tokens = list(words)
    return {
        "has_percent": any("%" in token for token in tokens),
        "has_total": any(token.strip(".,:;()") in TOTAL_LABEL for token in tokens),
        "numeric_tokens": sum(1 for token in tokens if re.match(r"^[+-]?\d", token)),
        "word_types": len(words),
    }


def resolve(doc, views):
    """Return how many feasible assignments survive role/value type constraints, and gold status."""
    from src.t088 import reader
    groups, options = identify.candidate_options(doc["case"], views)
    pairs = identify.feasible_pairs(options)
    cells = {cell["id"]: cell for cell in doc["case"]["row"]["cells"] if cell.get("value") is not None}
    kept = [pair for pair in pairs
            if all(compatible(doc["case"]["roles"][index], cells[edge["candidate_id"]])
                   for index, edge in enumerate(pair))]
    gold = 0
    for pair in kept:
        prediction = {"candidate_ids": [edge["candidate_id"] for edge in pair], "edges": list(pair)}
        if reader._strict_result(prediction, doc["case"], doc["reference"])["strict_pair"]:
            gold += 1
    resolved = len(pairs) > 1 and len(kept) == 1
    return {
        "feasible": len(pairs),
        "kept": len(kept),
        "pruned": len(kept) < len(pairs),
        "unique_after": len(kept) == 1,
        "resolved": resolved,
        "resolved_gold": resolved and gold == 1,
        "gold_after": gold,
    }