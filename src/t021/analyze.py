"""Report exact-ID T021 accuracy, completeness, and measured generation costs."""
from __future__ import annotations

import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import statistics

from src.t021.prepare import OUT, read_rows, sha, verify_freeze
from src.t021.judge import fingerprint


def load_index(path, method, allowed, allow_attempts=False):
    index = {}
    for row in read_rows(path):
        sid = row["sample_id"]
        if sid not in allowed or row.get("method") != method:
            raise ValueError(f"Unknown sample/method in {path}: {method}:{sid}")
        if sid in index and not allow_attempts:
            raise ValueError(f"Duplicate result in {path}: {method}:{sid}")
        if sid in index and row["attempt"] <= index[sid]["attempt"]:
            raise ValueError(f"Non-increasing judge attempt in {path}: {method}:{sid}")
        index[sid] = row
    return index


def measured(rows, field):
    values = []
    missing = []
    for row in rows:
        value = row.get(field)
        if isinstance(value, list) and field in ("calls", "reading_pages"):
            value = len(value)
        if value is None:
            missing.append(row["sample_id"])
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid measured cost {field}: {row['sample_id']}")
        values.append(value)
    return {"count_measured": len(values), "count_missing": len(missing),
            "missing_ids": missing, "sum": sum(values) if values else None,
            "mean": statistics.mean(values) if values else None,
            "median": statistics.median(values) if values else None,
            "p95": sorted(values)[math.ceil(.95 * len(values)) - 1] if values else None}


def summarize(expected, results, scores):
    expected = set(expected)
    generated = [results[sid] for sid in sorted(expected) if sid in results]
    grades = {sid: scores[sid] for sid in expected if sid in scores}
    numeric = {sid: row["score"] for sid, row in grades.items()
               if type(row.get("score")) in (int, float) and row["score"] in (0, 1)}
    missing_results = sorted(expected - results.keys())
    missing_judgments = sorted(expected - grades.keys())
    unresolved = sorted(sid for sid, row in grades.items() if row.get("unresolved_judge"))
    complete = bool(expected) and not (missing_results or missing_judgments or unresolved) and len(numeric) == len(expected)
    correct = sum(numeric.values())
    return {
        "expected_count": len(expected), "generated_count": len(generated),
        "scored_count": len(grades), "resolved_score_count": len(numeric),
        "correct": correct, "complete": complete,
        "accuracy": correct / len(expected) if complete else None,
        "accuracy_on_available_scores": correct / len(numeric) if numeric else None,
        "missing_result_ids": missing_results, "missing_judgment_ids": missing_judgments,
        "unresolved_judge_ids": unresolved,
        "execution_failure_count": sum(row["execution_status"] != "success" for row in generated),
        "empty_final_answer_count": sum(not row["predicted_answer"].strip() for row in generated),
        "truncated_sample_count": sum(bool(row.get("truncated") or row.get("truncation_count", 0)
                                           or row.get("length_choices", 0)) for row in generated),
        "final_truncated_sample_count": sum(bool(row.get("final_truncated")) for row in generated),
        "calls": measured(generated, "calls"), "reading_pages": measured(generated, "reading_pages"),
        "qa_reading_pages": measured(generated, "qa_reading_pages"),
        "image_exposures": measured(generated, "image_exposures"),
        "nav_page_exposures": measured(generated, "nav_page_exposures"),
        "answer_page_exposures": measured(generated, "answer_page_exposures"),
        "crop_image_exposures": measured(generated, "crop_image_exposures"),
        "elapsed_seconds": measured(generated, "elapsed_seconds"),
        "prompt_tokens": measured(generated, "prompt_tokens"),
        "completion_tokens": measured(generated, "completion_tokens"),
        "model_http_seconds": measured(generated, "model_http_seconds"),
    }


def scopes(ids, cohort):
    return {"all": ids,
            "answerable": {sid for sid in ids if cohort[sid]["group"] != "NA"},
            **{group: {sid for sid in ids if cohort[sid]["group"] == group}
               for group in ("NA", "single", "multi", "unannotated")}}


def exact_mcnemar(wins, losses):
    count = wins + losses
    if not count:
        return 1.
    return min(1., 2. * sum(math.comb(count, index) for index in range(min(wins, losses) + 1)) / 2 ** count)


def analyze(result_paths, score_paths, cohort_path, common_path, freeze_dir=OUT):
    manifest = verify_freeze(freeze_dir)
    cohort = {row["sample_id"]: row for row in read_rows(cohort_path)}
    full_frozen = {row["sample_id"]: row for row in read_rows(Path(freeze_dir) / "cohort.jsonl")}
    if any(full_frozen.get(sid) != row for sid, row in cohort.items()):
        raise ValueError("Analysis cohort differs from frozen metadata")
    common = {row["sample_id"] for row in read_rows(common_path)}
    if sha(common_path) != manifest["files"]["common200.jsonl"]:
        raise ValueError("Common comparison subset differs from the frozen common200")
    if not common <= full_frozen.keys():
        raise ValueError("Unknown common-subset identity")
    common &= cohort.keys()
    if result_paths.keys() != score_paths.keys():
        raise ValueError("Supply matching --results and --scores methods")
    all_results, all_scores, methods = {}, {}, {}
    for method in result_paths:
        results = load_index(result_paths[method], method, cohort)
        scores = load_index(score_paths[method], method, cohort, allow_attempts=True)
        for sid, row in scores.items():
            if sid not in results:
                raise ValueError(f"Judgment without generation: {method}:{sid}")
            if row["generation_fingerprint"] != fingerprint(results[sid], cohort[sid]):
                raise ValueError(f"Judgment generation mismatch: {method}:{sid}")
        all_results[method], all_scores[method] = results, scores
        planned = common if method.lower() == "doclens" else set(cohort)
        methods[method] = {
            "results_file": str(result_paths[method]), "results_sha256": sha(result_paths[method]) if Path(result_paths[method]).exists() else None,
            "scores_file": str(score_paths[method]), "scores_sha256": sha(score_paths[method]) if Path(score_paths[method]).exists() else None,
            "planned_scope": "common200" if method.lower() == "doclens" else "full1091",
            "planned": {name: summarize(ids, results, scores) for name, ids in scopes(planned, cohort).items()},
            "common200": {name: summarize(ids, results, scores) for name, ids in scopes(common, cohort).items()},
        }
    comparisons = []
    for first, second in combinations(methods, 2):
        first_scores, second_scores = all_scores[first], all_scores[second]
        paired = [sid for sid in sorted(common) if sid in first_scores and sid in second_scores
                  and not first_scores[sid]["unresolved_judge"] and not second_scores[sid]["unresolved_judge"]
                  and first_scores[sid]["score"] in (0, 1) and second_scores[sid]["score"] in (0, 1)]
        wins = sum(first_scores[sid]["score"] > second_scores[sid]["score"] for sid in paired)
        losses = sum(first_scores[sid]["score"] < second_scores[sid]["score"] for sid in paired)
        complete = len(paired) == len(common) and bool(common)
        comparisons.append({"first": first, "second": second, "expected_count": len(common),
                            "paired_count": len(paired), "complete": complete,
                            "first_wins": wins, "second_wins": losses,
                            "accuracy_delta_first_minus_second": (wins - losses) / len(common) if complete else None,
                            "mcnemar_exact_p": exact_mcnemar(wins, losses) if complete else None})
    return {"version": "T021_metrics_v1", "cohort_file": str(cohort_path), "cohort_sha256": sha(cohort_path),
            "common_file": str(common_path), "common_sha256": sha(common_path),
            "notes": ["Final accuracy is withheld while expected IDs or raw judge results are unresolved.",
                      "Execution failure scores use the declared zero override; raw judge scores remain in score JSONL.",
                      "reading_pages counts actual source-page reads reported by each adapter; for SD/SDP/DocMemo this is QA-page reads. Crops are not counted as source pages.",
                      "image_exposures counts image appearances times the number of generated samples, including repeated full-page images and crops; it is distinct from reading_pages.",
                      "DocLens separately reports nav_page_exposures, answer_page_exposures, and crop_image_exposures so OCR/page-navigation cost and crop-image cost remain distinguishable.",
                      "elapsed_seconds sums per-question elapsed time; concurrent sums are not GPU service wall time.",
                      "Accuracy on available scores is a progress statistic, not a completed baseline result."],
            "methods": methods, "paired_common200": comparisons}


def named_paths(values):
    result = {}
    for value in values:
        name, separator, path = value.partition("=")
        if not separator or not name or not path or name in result:
            raise ValueError("Paths must use distinct METHOD=PATH entries")
        result[name] = Path(path)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", action="append", required=True, metavar="METHOD=PATH")
    parser.add_argument("--scores", action="append", required=True, metavar="METHOD=PATH")
    parser.add_argument("--cohort", type=Path, default=OUT / "cohort.jsonl")
    parser.add_argument("--common-cohort", type=Path, default=OUT / "common200.jsonl")
    parser.add_argument("--freeze-dir", type=Path, default=OUT)
    parser.add_argument("--output-file", type=Path, default=OUT / "metrics.json")
    args = parser.parse_args()
    result = analyze(named_paths(args.results), named_paths(args.scores), args.cohort, args.common_cohort, args.freeze_dir)
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for name, method in result["methods"].items():
        print(json.dumps({"method": name, "scope": method["planned_scope"],
                          **{key: method["planned"]["all"][key] for key in
                             ("expected_count", "generated_count", "resolved_score_count", "accuracy", "complete")}}))


if __name__ == "__main__":
    main()
