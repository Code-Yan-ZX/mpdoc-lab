"""Reconcile committed evaluations locally; never calls a model or edits raw results.

Run from any directory: python3 scripts/summarize_experiments.py
Requires numpy (already used by the experiment environment).
"""

import ast
from collections import Counter
import hashlib
import json
from math import comb
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "research/results"
OUTPUT = RESULTS / "experiment_review/metrics.json"
RUNS = {
    "docmemo_gpt41": ("T002/full_R1_eval_gpt41.jsonl", "gpt-4.1"),
    "legacy_gpt41": ("T002/full_R2_eval_gpt41.jsonl", "gpt-4.1"),
    "official_gpt41": ("T003/sd_official_eval_gpt41.jsonl", "gpt-4.1"),
    "docmemo_gpt56": ("T002/full_R1_eval_gpt56luna.jsonl", "gpt-5.6-luna"),
    "legacy_gpt56": ("T002/full_R2_eval_gpt56luna.jsonl", "gpt-5.6-luna"),
    "docmemo_seed1_gpt56": ("T002/full_R3_eval_gpt56luna.jsonl", "gpt-5.6-luna"),
    "A0": ("T002/full_R2_eval_gpt6luna.jsonl", "gpt-6-luna"),
    **{arm: (f"T010/{arm}_eval_gpt6luna.jsonl", "gpt-6-luna")
       for arm in ("A1", "A2", "A3")},
    **{arm: (f"T011/{arm}_eval_gpt6luna.jsonl", "gpt-6-luna")
       for arm in ("E", "ER", "EC")},
    **{arm: (f"T012/{arm}_eval_gpt6luna.jsonl", "gpt-6-luna")
       for arm in ("B", "S0", "S1")},
    **{arm: (f"T013/{arm}_eval_gpt6luna.jsonl", "gpt-6-luna")
       for arm in ("P0", "P1", "P2")},
    **{name: (path, "deepseek-flash") for name, path in {
        "contrastive_baseline": "T005/R2_eval_deepseekflash.jsonl",
        "contrastive": "T005/contrastive_eval_deepseekflash.jsonl",
        "sufficiency": "T006/sufficiency_eval_deepseekflash.jsonl",
        **{f"summary_{arm}": f"T007/diag_{arm}_eval_deepseekflash.jsonl"
           for arm in ("control", "swap", "none")},
    }.items()},
    **{f"molorag_{arm}": (f"T008/eval/{arm}_eval_gpt6luna.jsonl", "gpt-6-luna")
       for arm in ("base", "beamsearch", "beamsearch_LoRA")},
    "doclens_subset": ("T009/eval/doclens_shard1_eval_gpt6luna.jsonl", "gpt-6-luna"),
}


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def text_value(value):
    if isinstance(value, list):
        return " ".join(text_value(part) for part in value).strip()
    return "" if value is None else str(value).strip()


def identity(row):
    pages = row.get("evidence_pages", [])
    if isinstance(pages, str):
        pages = ast.literal_eval(pages)
    return row["doc_id"], row["question"], tuple(sorted(int(p) for p in pages))


def correct(row):
    # bool(-1) is True; summing raw scores instead subtracts parse failures.
    # Both are wrong for a binary accuracy metric.
    return int(row.get("score") == 1 and not row.get("error"))


def accuracy(rows):
    n = len(rows)
    total = sum(correct(row) for row in rows)
    return {"n": n, "correct": total, "accuracy_pct": 100 * total / n if n else None}


def summarize(rows, judge, path):
    by_dq = Counter((r["doc_id"], r["question"]) for r in rows)
    by_id = Counter(identity(r) for r in rows)
    result = {
        "eval_file": str(Path("research/results") / path), "judge": judge,
        "sha256": hashlib.sha256((RESULTS / path).read_bytes()).hexdigest(),
        **accuracy(rows),
        "answerable": accuracy([r for r in rows if r.get("is_notanswerable_gt") is False]),
        "not_answerable": accuracy([r for r in rows if r.get("is_notanswerable_gt") is True]),
        "unknown_gt_rows": sum("is_notanswerable_gt" not in r for r in rows),
        "score_minus1": sum(r.get("score") == -1 for r in rows),
        "error_rows": sum(bool(r.get("error")) for r in rows),
        "empty_predictions": sum(not text_value(r.get("predicted_answer")) for r in rows),
        "doc_question_keys": len(by_dq), "full_identity_keys": len(by_id),
        "repeated_full_identity_rows": sum(n - 1 for n in by_id.values()),
    }
    if judge == "gpt-4.1":
        flips = sum(correct(r) and r.get("is_notanswerable_gt") is False
                    and not text_value(r.get("predicted_answer")) for r in rows)
        count = result["correct"] - flips
        result["historical_empty_answer_correction"] = {
            "flips": flips, "correct": count, "n": len(rows),
            "accuracy_pct": 100 * count / len(rows),
        }
    return result


def unique_index(rows):
    out = {identity(r): r for r in rows}
    if len(out) != len(rows):
        raise ValueError("Ambiguous sample identity: use an explicitly filtered comparison")
    return out


def bootstrap_difference(differences):
    # Resampling the histogram of aligned per-sample differences is exactly
    # equivalent to bootstrapping paired rows, with much less memory.
    differences = np.asarray(differences, dtype=float)
    values, counts = np.unique(differences, return_counts=True)
    rng = np.random.default_rng(20261016)
    n = len(differences)
    draws = rng.multinomial(n, counts / n, size=100000)
    boot = draws @ values / n * 100
    return {
        "n": n, "delta_pp": float(differences.mean() * 100),
        "paired_bootstrap_ci95_pp": np.quantile(boot, [0.025, 0.975]).tolist(),
    }


def paired(a, b, group=None, drop_ambiguous=False):
    if drop_ambiguous:
        # Some old merges lost the evidence-page identity before judging.
        # Exclude every occurrence of those ambiguous questions from paired stats.
        bad = set()
        for rows in (a, b):
            counts = Counter((r["doc_id"], r["question"]) for r in rows)
            bad.update(key for key, count in counts.items() if count > 1)
        a = [r for r in a if (r["doc_id"], r["question"]) not in bad]
        b = [r for r in b if (r["doc_id"], r["question"]) not in bad]
    ia, ib = unique_index(a), unique_index(b)
    keys = sorted(set(ia) & set(ib))
    if group is not None:
        keys = [k for k in keys if ib[k].get("is_notanswerable_gt") is group]
    av, bv = [correct(ia[k]) for k in keys], [correct(ib[k]) for k in keys]
    diffs = [x - y for x, y in zip(av, bv)]
    result = bootstrap_difference(diffs)
    wins, losses = diffs.count(1), diffs.count(-1)
    m = wins + losses
    p = min(1.0, 2 * sum(comb(m, i) for i in range(min(wins, losses) + 1)) / 2**m) if m else 1.0
    result.update(wins=wins, losses=losses, mcnemar_exact_p=p,
                  correct_a=sum(av), correct_b=sum(bv))
    return result


def main():
    rows = {name: read_rows(RESULTS / path) for name, (path, _) in RUNS.items()}
    out = {
        "rules": {
            "correctness": "score == 1 and no pipeline error; -1/errors count as incorrect",
            "headline_denominator": "all stored evaluation rows, without doc/question deduplication",
            "paired_identity": "doc_id, question, sorted GT evidence_pages; reject collisions",
            "bootstrap": "100000 paired resamples; seed 20261016; intervals in percentage points",
            "gpt41_correction": "only answerable empty predictions scored 1 become 0; keep denominator",
            "scope": "local recount of existing judge files; no new inference or evaluation",
        },
        "runs": {name: summarize(rows[name], judge, path)
                 for name, (path, judge) in RUNS.items()},
    }
    comparisons = {
        "retry_on_at_cap9": ("A0", "A1"),
        "retry_on_without_cap": ("A2", "A3"),
        "cap_on_with_retry": ("A0", "A2"),
        "cap_on_without_retry": ("A1", "A3"),
        "both_on_minus_both_off": ("A0", "A3"),
        "contrastive_minus_baseline": ("contrastive", "contrastive_baseline"),
        "sufficiency_minus_baseline_on_pilot": ("sufficiency", "contrastive_baseline"),
    }
    out["paired_comparisons"] = {
        name: paired(rows[a], rows[b]) for name, (a, b) in comparisons.items()
    }
    for arm in ("ER", "EC"):
        for label, group in (("all", None), ("answerable", False), ("NA", True)):
            out["paired_comparisons"][f"{arm}_minus_E_{label}"] = paired(rows[arm], rows["E"], group)
    for label, group in (("answerable", False), ("NA", True)):
        out["paired_comparisons"][f"sufficiency_minus_baseline_{label}"] = paired(
            rows["sufficiency"], rows["contrastive_baseline"], group)
    out["paired_comparisons"]["sleuth_same_candidates_excluding_ambiguous_question"] = paired(
        rows["S0"], rows["B"], drop_ambiguous=True)
    arms = {arm: unique_index(rows[arm]) for arm in ("A0", "A1", "A2", "A3")}
    keys = sorted(set.intersection(*(set(v) for v in arms.values())))
    vectors = {arm: np.array([correct(index[k]) for k in keys]) for arm, index in arms.items()}
    a0, a1, a2, a3 = (vectors[arm] for arm in ("A0", "A1", "A2", "A3"))
    out["T010_factorial"] = {
        "retry_on_average": bootstrap_difference((a0 + a2 - a1 - a3) / 2),
        "cap_on_average": bootstrap_difference((a0 + a1 - a2 - a3) / 2),
        "interaction_A0_minus_A1_minus_A2_plus_A3": bootstrap_difference(a0 - a1 - a2 + a3),
    }
    p1 = read_rows(RESULTS / "T013/P1_samples.jsonl")
    p2 = read_rows(RESULTS / "T013/P2_samples.jsonl")
    out["T013_intervention_audit"] = {
        "P1_rows": len(p1), "P1_rows_with_any_mask": sum(r.get("n_masked", 0) > 0 for r in p1),
        "P1_rows_with_relevant_blocks": sum(r.get("n_relevant", 0) > 0 for r in p1),
        "P2_rows": len(p2), "P2_rows_with_crop": sum(r.get("crop_bbox") is not None for r in p2),
        "P2_rows_with_relevant_blocks": sum(r.get("n_relevant", 0) > 0 for r in p2),
        "P2_rows_with_upscale": sum(r.get("upscale", 1) > 1 for r in p2),
        "verdict": "INVALID REGION ABLATION: every treatment row falls back to the full page",
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
    for name, run in out["runs"].items():
        print(f"{name:25s} {run['correct']:4d}/{run['n']:<4d} {run['accuracy_pct']:6.2f}%")
    for name, value in out["paired_comparisons"].items():
        print(f"{name}: delta={value['delta_pp']:+.2f} pp, p={value['mcnemar_exact_p']:.4g}, n={value['n']}")
    print(json.dumps(out["T010_factorial"], ensure_ascii=False))
    print(json.dumps(out["T013_intervention_audit"], ensure_ascii=False))
    print(f"Saved {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
