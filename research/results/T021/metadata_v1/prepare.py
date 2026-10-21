"""Freeze T021 identities and the DocLens subset using dataset metadata only."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T021"
DATASET = ROOT / "data/MMLongBench/samples.json"
SEED = 20261021
STRATA = ("NA", "single", "multi", "unannotated")


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_rows(path):
    path = Path(path)
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def classify(sample):
    if sample["answer"] == "Not answerable":
        return "NA"
    count = len(set(sample.get("evidence_pages", [])))
    return "multi" if count > 1 else "single" if count == 1 else "unannotated"


def metadata_cohort(samples):
    identities = set()
    rows = []
    for index, sample in enumerate(samples):
        identity = (sample["doc_id"], sample["question"], tuple(sample["evidence_pages"]))
        if identity in identities:
            raise ValueError(f"Duplicate exact dataset identity at row {index}")
        identities.add(identity)
        rows.append({"sample_id": f"mmlb-{index:04d}", "dataset_index": index,
                     "group": classify(sample), "evidence_page_count": len(set(sample["evidence_pages"])),
                     "input_sha256": digest(sample), "input": sample})
    return rows


def proportional_allocation(counts, size):
    total = sum(counts.values())
    exact = {key: size * counts[key] / total for key in STRATA}
    result = {key: math.floor(exact[key]) for key in STRATA}
    order = sorted(STRATA, key=lambda key: (-(exact[key] - result[key]), key))
    for key in order[:size - sum(result.values())]:
        result[key] += 1
    return result


def freeze(dataset=DATASET, output=OUT, seed=SEED, size=200):
    dataset, output = Path(dataset), Path(output)
    samples = read_rows(dataset)
    if len(samples) != 1091:
        raise ValueError(f"T021 requires the original 1091 questions, got {len(samples)}")
    cohort = metadata_cohort(samples)
    counts = Counter(row["group"] for row in cohort)
    allocation = proportional_allocation(counts, size)
    rng = random.Random(seed)
    selected = []
    for group in STRATA:
        selected.extend(rng.sample([row for row in cohort if row["group"] == group], allocation[group]))
    selected.sort(key=lambda row: row["dataset_index"])
    common_ids = {row["sample_id"] for row in selected}
    smoke = []
    for group, count in (("NA", 2), ("single", 1), ("multi", 2), ("unannotated", 1)):
        pool = [row for row in cohort if row["group"] == group and row["sample_id"] not in common_ids]
        smoke.extend(rng.sample(pool, count))
    smoke.sort(key=lambda row: row["dataset_index"])
    contents = {"cohort.jsonl": cohort, "common200.jsonl": selected, "smoke.jsonl": smoke}
    expected = {name: b"".join(canonical(row) + b"\n" for row in rows) for name, rows in contents.items()}
    manifest_path = output / "freeze.json"
    if manifest_path.exists():
        manifest = read_rows(manifest_path)
        for name, content in expected.items():
            if not (output / name).exists() or (output / name).read_bytes() != content:
                raise ValueError(f"Existing immutable freeze differs: {name}")
            if manifest["files"][name] != sha(output / name):
                raise ValueError(f"Frozen file hash mismatch: {name}")
        if manifest["dataset_sha256"] != sha(dataset) or manifest["seed"] != seed:
            raise ValueError("Existing freeze has a different dataset or seed")
        return manifest
    if any((output / name).exists() for name in expected):
        raise ValueError("Partial freeze exists; inspect it before creating a new freeze")
    output.mkdir(parents=True, exist_ok=True)
    for name, content in expected.items():
        with (output / name).open("xb") as handle:
            handle.write(content)
    manifest = {
        "version": "T021_metadata_freeze_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed, "dataset": str(dataset.resolve()), "dataset_sha256": sha(dataset),
        "identity_rule": "mmlb-{zero_based_original_dataset_index:04d}; exact doc/question/evidence_pages",
        "selection": "Metadata-only proportional stratified random sample; largest remainder allocation; no historical predictions, grades, or traces read",
        "stratum_rule": "NA by answer label; otherwise unique evidence page count: 0=unannotated, 1=single, >=2=multi",
        "full_count": len(cohort), "full_strata": dict(counts), "common_count": len(selected),
        "common_strata": dict(Counter(row["group"] for row in selected)),
        "common_ids": [row["sample_id"] for row in selected],
        "smoke_count": len(smoke), "smoke_ids": [row["sample_id"] for row in smoke],
        "smoke_strata": dict(Counter(row["group"] for row in smoke)),
        "smoke_common_overlap": [], "smoke_in_full": True,
        "smoke_policy": "Smoke is disjoint from common200; regenerate smoke questions in formal full1091, do not reuse smoke answers",
        "files": {name: sha(output / name) for name in expected},
        "preparation_code_sha256": sha(Path(__file__)),
        "evaluator_sha256": sha(ROOT / "evaluation/evaluate_responses.py"),
    }
    with manifest_path.open("x", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return manifest


def verify_freeze(output=OUT):
    output = Path(output)
    manifest = read_rows(output / "freeze.json")
    if not isinstance(manifest, dict):
        raise ValueError("Missing T021 freeze.json")
    for name, expected in manifest["files"].items():
        if sha(output / name) != expected:
            raise ValueError(f"Frozen file hash mismatch: {name}")
    if sha(manifest["dataset"]) != manifest["dataset_sha256"]:
        raise ValueError("Dataset changed after the freeze")
    if sha(ROOT / "evaluation/evaluate_responses.py") != manifest["evaluator_sha256"]:
        raise ValueError("Official evaluator changed after the freeze")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = verify_freeze(args.output_dir) if args.verify else freeze(args.dataset, args.output_dir)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
