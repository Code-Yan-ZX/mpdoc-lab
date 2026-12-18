"""Shared loaders and evidence-set helpers for the T091 identifiability study."""

from collections import defaultdict
import json
from pathlib import Path

from src.t087 import binding
from src.t088 import reader
from src.t090 import followup

ROOT = Path("research/results/T091")
T089 = Path("research/results/T089")
T090 = Path("research/results/T090")
REFERENCE_PATHS = (T089 / "cohort_reference.jsonl", T089 / "cohort_remainder/cohort_reference.jsonl")
OBSERVATION_PATH = T090 / "observations.jsonl"
SPAN_PATH = T090 / "assessment/predictions.jsonl"


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def keyed(rows):
    rows = list(rows)
    table = {row["id"]: row for row in rows}
    if len(table) != len(rows):
        raise ValueError("Duplicate document identifier")
    return table


def write_rows(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as dest:
        for row in rows:
            dest.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as dest:
        json.dump(value, dest, ensure_ascii=False, indent=2)
        dest.write("\n")


def load_reference():
    return keyed(row for path in REFERENCE_PATHS for row in read_rows(path))


def load_observations():
    return keyed(read_rows(OBSERVATION_PATH))


def load_spans():
    return {row["id"]: row.get("interleaved_views", []) for row in read_rows(SPAN_PATH)}


def _part_meta(views):
    first = views[0]
    return {
        "part_id": first["part_id"],
        "page": first["page"],
        "kind": first.get("kind"),
        "table_match": bool(first.get("table_match")),
        "caption_number": first.get("caption_number"),
        "words": max(view.get("words", 0) for view in views),
        "views": len(views),
        "rows": sum(len(view.get("rows") or []) for view in views),
    }


def load_documents(limit=None):
    """Return documents with readable header views grouped by physical table part."""
    references = load_reference()
    observations = load_observations()
    spans = load_spans()
    documents = []
    for ident, observation in observations.items():
        reference = references.get(ident)
        if reference is None:
            raise ValueError(f"Missing reference for {ident}")
        case = observation["case"]
        if not case.get("row") or not case.get("target_part"):
            continue
        views = list(observation["views"]) + list(spans.get(ident, []))
        readable = [view for view in views if view.get("rows")]
        groups = defaultdict(list)
        for view in readable:
            groups[view["part_id"]].append(view)
        if not groups:
            continue
        parts = sorted(groups)
        meta = {part: _part_meta(groups[part]) for part in parts}
        documents.append({
            "id": ident,
            "partition": observation.get("source_partition"),
            "stratum": reference["stratum"],
            "case": case,
            "reference": reference,
            "groups": {part: groups[part] for part in parts},
            "parts": parts,
            "meta": meta,
            "full_views": list(observation["views"]) + list(spans.get(ident, [])),
        })
        if limit is not None and len(documents) >= limit:
            break
    if len({doc["id"] for doc in documents}) != len(documents):
        raise ValueError("Duplicate document after loading")
    return documents


def views_for(doc, parts):
    return [view for part in parts for view in doc["groups"][part]]


def select(doc, parts):
    if not parts:
        return {"candidate_ids": [None, None], "edges": [None, None]}
    return followup.nearest_before_row(doc["case"], views_for(doc, parts))


def score(doc, parts):
    prediction = select(doc, parts)
    result = reader._strict_result(prediction, doc["case"], doc["reference"])
    return prediction, result


def cost(doc, parts):
    return sum(doc["meta"][part]["words"] for part in parts)


def area(doc, parts):
    import pymupdf
    total = 0.0
    for part in parts:
        for view in doc["groups"][part]:
            total = max(total, pymupdf.Rect(view["read_bbox"]).get_area())
    return total


def document_record(doc):
    return {
        "id": doc["id"],
        "partition": doc["partition"],
        "stratum": doc["stratum"],
        "parts": [
            {"part_id": part, **doc["meta"][part]}
            for part in doc["parts"]
        ],
        "role_values": [cell["value"][0] for cell in doc["case"]["row"]["cells"] if cell.get("value") is not None],
    }