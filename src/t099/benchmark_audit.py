"""Audit overlap, composition, and annotation consistency of the T091-T098 benchmark."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
from urllib.parse import urlparse

import pymupdf

from src.t091 import common

TRAIN_INPUT = Path("research/results/T089/cohort_input.jsonl")
TRAIN_REMAINDER = Path("research/results/T089/cohort_remainder/cohort_input.jsonl")
TRAIN_REF = Path("research/results/T089/cohort_reference.jsonl")
TRAIN_REF_REMAINDER = Path("research/results/T089/cohort_remainder/cohort_reference.jsonl")
FRESH = (Path("research/results/T093_fresh"), Path("research/results/T094_val"))
OUT = Path("research/results/T099")


def load(paths):
    return [row for path in paths for row in common.read_rows(path)]


def _normalized(text):
    return re.sub(r"\s+", " ", text.strip().casefold())


def text_check(references, inputs):
    pdfs = {row["id"]: row["pdf"] for row in inputs}
    values = headers = 0
    value_hits = header_hits = 0
    failures = []
    for row in references:
        with pymupdf.open(pdfs[row["id"]]) as document:
            for expected in row["expected"]:
                values += 1
                words = [word for word in document[expected["page"] - 1].get_text("words")
                         if word[0] < expected["box"][2] and word[2] > expected["box"][0]
                         and word[1] < expected["box"][3] and word[3] > expected["box"][1]]
                if any(_normalized(word[4]) == _normalized(expected["text"])
                       or _normalized(expected["text"]) in _normalized(word[4]) for word in words):
                    value_hits += 1
                else:
                    failures.append({"id": row["id"], "kind": "value", "text": expected["text"]})
            for header in row["source_headers"]:
                headers += 1
                words = [word for word in document[header["page"] - 1].get_text("words")
                         if word[0] < header["box"][2] and word[2] > header["box"][0]
                         and word[1] < header["box"][3] and word[3] > header["box"][1]]
                if words:
                    header_hits += 1
                else:
                    failures.append({"id": row["id"], "kind": "header"})
    return {"values": values, "value_text_hits": value_hits,
            "source_headers": headers, "source_header_nonempty": header_hits,
            "failures": failures}


def domains(rows):
    result = Counter()
    for row in rows:
        url = row.get("source_url") or ""
        host = urlparse(url).netloc.casefold()
        result[host] += 1
    return dict(result.most_common(10))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    train_input = load([TRAIN_INPUT, TRAIN_REMAINDER])
    train_ref = load([TRAIN_REF, TRAIN_REF_REMAINDER])
    fresh_input = load([path / "cohort_input.jsonl" for path in FRESH])
    fresh_ref = load([path / "cohort_reference.jsonl" for path in FRESH])
    train_ids = {row["id"] for row in train_input}
    fresh_ids = {row["id"] for row in fresh_input}
    train_bytes = {row["pdf_sha256"] for row in train_input}
    fresh_bytes = {row["pdf_sha256"] for row in fresh_input}
    train_first = {row.get("first_page_sha256") for row in train_ref if row.get("first_page_sha256")}
    fresh_first = {row.get("first_page_sha256") for row in fresh_ref if row.get("first_page_sha256")}
    summary = {
        "train": {
            "n": len(train_input), "strata": dict(Counter(row["stratum"] for row in train_ref)),
            "domains": domains(train_ref), "roles": len({tuple(row["roles"]) for row in train_input}),
        },
        "fresh": {
            "n": len(fresh_input), "strata": dict(Counter(row["stratum"] for row in fresh_ref)),
            "domains": domains(fresh_ref), "roles": len({tuple(row["roles"]) for row in fresh_input}),
            "by_cohort": {path.name: len(common.read_rows(path / "cohort_input.jsonl")) for path in FRESH},
        },
        "overlap": {
            "id": len(train_ids & fresh_ids), "pdf_sha256": len(train_bytes & fresh_bytes),
            "first_page_sha256": len(train_first & fresh_first),
        },
        "annotation_consistency": {
            "train_expected_values": sum(len(row["expected"]) for row in train_ref),
            "fresh_expected_values": sum(len(row["expected"]) for row in fresh_ref),
            "train_source_headers": sum(len(row["source_headers"]) for row in train_ref),
            "fresh_source_headers": sum(len(row["source_headers"]) for row in fresh_ref),
            "fresh_missing_header_target_headers": sum(
                all(item is None for item in row["target_headers"]) for row in fresh_ref if row["stratum"] == "missing_header"),
            "fresh_missing_header_total": sum(row["stratum"] == "missing_header" for row in fresh_ref),
        },
        "value_types": {
            "train_percent": sum("%" in row["values"][i] for row in train_ref for i in range(2)),
            "fresh_percent": sum("%" in row["values"][i] for row in fresh_ref for i in range(2)),
        },
        "fresh_native_text_check": text_check(fresh_ref, fresh_input),
    }
    common.write_json(args.out / "benchmark_audit.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()