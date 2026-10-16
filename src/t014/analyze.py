"""Summarize T014 rejudging using exact pilot identities and genuinely paired tests.

Missing files are reported as unjudged. A partial file has an observed-row descriptive
accuracy, but no completed-cohort headline accuracy. No model calls are made.
"""

import argparse
from collections import Counter
from math import comb
from pathlib import Path

import numpy as np

from common import DEFAULT_OUTPUT, ROOT, identity, read_rows, sha256, unique_index, write_json


def correct(row):
    return int(row.get("score") == 1 and not row.get("error"))


def accuracy(index, expected_keys):
    keys = set(expected_keys)
    observed = keys & set(index)
    count = sum(correct(index[key]) for key in observed)
    complete = len(observed) == len(keys)
    return {
        "status": "complete" if complete else "unjudged" if not observed else "partial",
        "n_expected": len(keys), "n_evaluated": len(observed), "n_missing": len(keys - observed),
        "correct": count,
        "accuracy_pct": 100 * count / len(keys) if keys and complete else None,
        "observed_rows_accuracy_pct": 100 * count / len(observed) if observed else None,
        "score_minus1": sum(index[key].get("score") == -1 for key in observed),
        "error_rows": sum(bool(index[key].get("error")) for key in observed),
        "missing_score_rows": sum("score" not in index[key] for key in observed),
    }


def paired(a, b, expected_keys, resamples=100000, seed=20261016):
    expected_keys = set(expected_keys)
    keys = sorted(expected_keys & set(a) & set(b))
    result = {
        "status": "complete" if len(keys) == len(expected_keys) else "unjudged" if not keys else "partial",
        "n_expected": len(expected_keys), "n": len(keys), "n_missing_pairs": len(expected_keys) - len(keys),
        "delta_pp": None, "paired_bootstrap_ci95_pp": None, "mcnemar_exact_p": None,
    }
    if not keys:
        return result
    differences = np.array([correct(a[key]) - correct(b[key]) for key in keys], dtype=int)
    values, counts = np.unique(differences, return_counts=True)
    # Each multinomial draw resamples the joint, aligned row difference. This is
    # algebraically identical to paired row bootstrapping, not independent-arm sampling.
    draws = np.random.default_rng(seed).multinomial(len(keys), counts / len(keys), size=resamples)
    boot = draws @ values / len(keys) * 100
    wins, losses = int((differences == 1).sum()), int((differences == -1).sum())
    discordant = wins + losses
    exact_p = min(1., 2 * sum(comb(discordant, i) for i in range(min(wins, losses) + 1)) / 2 ** discordant) if discordant else 1.
    result.update({
        "delta_pp": float(differences.mean() * 100),
        "paired_bootstrap_ci95_pp": np.quantile(boot, [.025, .975]).tolist(),
        "wins": wins, "losses": losses, "ties": len(keys) - discordant,
        "correct_a": sum(correct(a[key]) for key in keys),
        "correct_b": sum(correct(b[key]) for key in keys), "mcnemar_exact_p": exact_p,
    })
    return result


def make_groups(metadata):
    return {
        "overall": set(metadata),
        "A": {key for key, row in metadata.items() if not row["is_notanswerable_gt"]},
        "NA": {key for key, row in metadata.items() if row["is_notanswerable_gt"]},
        **{f"response_type={value}": {key for key, row in metadata.items() if row["response_type"] == value}
           for value in sorted({row["response_type"] for row in metadata.values()})},
    }


def analyze(metadata_file, eval_files, output_file, resamples=100000, seed=20261016):
    metadata = unique_index(read_rows(metadata_file), "pilot metadata")
    groups = make_groups(metadata)
    runs, indices = {}, {}
    for name, path in eval_files.items():
        path = Path(path)
        if path.exists():
            rows = read_rows(path)
            index = unique_index(rows, str(path))
            pilot_index = {key: row for key, row in index.items() if key in metadata}
            for key, row in pilot_index.items():
                if "is_notanswerable_gt" in row and row["is_notanswerable_gt"] != metadata[key]["is_notanswerable_gt"]:
                    raise ValueError(f"GT type mismatch in {name}: {key!r}")
            detail = {"file_exists": True, "sha256": sha256(path), "file_rows": len(rows),
                      "out_of_pilot_rows": len(index) - len(pilot_index)}
        else:
            pilot_index, detail = {}, {"file_exists": False, "file_rows": 0, "out_of_pilot_rows": 0}
        indices[name] = pilot_index
        runs[name] = {"path": str(path.resolve()), **detail,
                      "groups": {label: accuracy(pilot_index, keys) for label, keys in groups.items()}}

    comparisons = {}
    requested_pairs = [("t006_full", "r2"), ("t006_no_consolidation", "r2"), ("t006_full", "t006_no_consolidation")]
    requested_pairs.extend((name, "r2") for name in indices if name not in {"r2", "t006_full", "t006_no_consolidation"})
    for name_a, name_b in requested_pairs:
        if name_a not in indices or name_b not in indices:
            continue
        comparisons[f"{name_a}_minus_{name_b}"] = {
            label: paired(indices[name_a], indices[name_b], keys, resamples, seed)
            for label, keys in groups.items()
        }
    result = {
        "rules": {
            "judge": "gpt-6-luna (pass unchanged evaluation prompt; analyzer does not call models)",
            "correct": "score == 1 and no error; every present row stays in its denominator, including -1 and errors",
            "identity": "doc_id, question, sorted GT evidence_pages; duplicate full identities are rejected",
            "scope": "exact stored T006 pilot cohort, selected by full identity from each evaluation file",
            "incomplete_files": "missing is unjudged; partial-cohort headline accuracy remains null, observed accuracy is descriptive only",
            "grouping": "A/NA by benchmark GT; response_type groups use original T006 final type for all arms, including R2",
            "bootstrap": f"{resamples} paired row resamples via difference histogram; seed={seed}; percentage points",
            "mcnemar": "two-sided exact conditional binomial test on discordant aligned pairs",
            "multiplicity": "stratified p-values are exploratory and not multiplicity-adjusted",
            "causal_limit": "full minus no_consolidation reuses one generated trajectory; it isolates final consolidation on that trajectory, not a controller treatment effect",
        },
        "metadata": {"path": str(Path(metadata_file).resolve()), "sha256": sha256(metadata_file), "n": len(metadata)},
        "runs": runs, "paired_comparisons": comparisons,
        "pilot_costs": {field: {"mean": float(np.mean([row[field] for row in metadata.values() if row.get(field) is not None])),
                                 "distribution": dict(Counter(row[field] for row in metadata.values() if row.get(field) is not None))}
                        for field in ("n_pages", "n_qa_calls")},
    }
    write_json(output_file, result)
    for name, run in runs.items():
        group = run["groups"]["overall"]
        if group["accuracy_pct"] is None:
            print(f"{name}: {group['status']} ({group['n_evaluated']}/{group['n_expected']} rows; no completed-cohort accuracy)")
        else:
            print(f"{name}: {group['correct']}/{group['n_expected']} = {group['accuracy_pct']:.2f}%")
    for name, comparison in comparisons.items():
        value = comparison["overall"]
        if value["delta_pp"] is not None:
            print(f"{name}: {value['delta_pp']:+.2f} pp, CI={value['paired_bootstrap_ci95_pp']}, p={value['mcnemar_exact_p']:.5g}, n={value['n']} ({value['status']})")
    print(f"Saved {Path(output_file).resolve()}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--metadata-file", type=Path)
    parser.add_argument("--full-eval", type=Path)
    parser.add_argument("--no-consolidation-eval", type=Path)
    parser.add_argument("--baseline-eval", type=Path, default=ROOT / "research/results/T002/full_R2_eval_gpt6luna.jsonl")
    parser.add_argument("--additional-eval", action="append", default=[], metavar="NAME=PATH",
                        help="Also compare another pilot evaluation to R2, using the same exact identities")
    parser.add_argument("--output-file", type=Path)
    parser.add_argument("--bootstrap-resamples", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=20261016)
    args = parser.parse_args()
    if args.bootstrap_resamples < 1:
        parser.error("--bootstrap-resamples must be positive")
    paths = {
        "r2": args.baseline_eval,
        "t006_full": args.full_eval or args.eval_dir / "t006_full_eval_gpt6luna.jsonl",
        "t006_no_consolidation": args.no_consolidation_eval or args.eval_dir / "t006_no_consolidation_eval_gpt6luna.jsonl",
    }
    for argument in args.additional_eval:
        name, separator, value = argument.partition("=")
        if not separator or not name or not value or name in paths:
            parser.error(f"Invalid or duplicate --additional-eval: {argument!r}")
        paths[name] = Path(value)
    analyze(args.metadata_file or args.eval_dir / "pilot_metadata.jsonl", paths,
            args.output_file or args.eval_dir / "metrics.json", args.bootstrap_resamples, args.seed)


if __name__ == "__main__":
    main()
