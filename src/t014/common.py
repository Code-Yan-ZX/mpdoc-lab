"""Local-only identity and file helpers shared by the T014 scripts."""

import ast
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT = ROOT / "research/results/T014"


def read_rows(path):
    path = Path(path)
    content = path.read_text(encoding="utf-8").strip()
    if not content:
        return []
    if content.startswith("["):
        rows = json.loads(content)
    else:
        rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected JSON objects in {path}")
    return rows


def pages(value):
    if isinstance(value, str):
        value = ast.literal_eval(value)
    if value is None:
        value = []
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"Invalid evidence pages: {value!r}")
    return tuple(sorted(int(page) for page in value))


def identity(row):
    source = row.get("input", row)
    doc_id = row.get("doc_id", source.get("doc_id"))
    question = row.get("question", source.get("question"))
    if not doc_id or not question:
        raise ValueError("Missing doc_id or question")
    evidence = row.get("gt_evidence_pages", row.get("evidence_pages", source.get("evidence_pages")))
    if evidence is None:
        raise ValueError(f"Missing GT evidence-page identity for {doc_id}: {question}")
    return doc_id, question, pages(evidence)


def sample_id(key):
    return hashlib.sha256(json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def unique_index(rows, label="rows"):
    out = {}
    for row in rows:
        key = identity(row)
        if key in out:
            raise ValueError(f"Duplicate full identity in {label}: {key!r}")
        out[key] = row
    return out


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
