"""Audit overlap, composition, and annotation consistency of the T091-T098 benchmark."""

import argparse
from collections import Counter
import json
from pathlib import Path
from urllib.parse import urlparse

from src.t091 import common

TRAIN_INPUT = Path("research/results/T089/cohort_input.jsonl")
TRAIN_REMAINDER = Path("research/results/T089/cohort_remainder/cohort_input.jsonl")
TRAIN_REF = Path("research/results/T089/cohort_reference.jsonl")
TRAIN_REF_REMAINDER = Path("research/results/T089/cohort_remainder/cohort_reference.jsonl")
FRESH = (Path("research/results/T093_fresh"), Path("research/results/T094_val"))
OUT = Path("research/results/T099")


def load(paths):
    return [row for path in paths for row in common.read_rows(path)]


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
    }
    common.write_json(args.out / "benchmark_audit.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()