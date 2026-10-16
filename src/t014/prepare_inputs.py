"""Prepare exact-identity T006 rejudging and consolidation removal; never calls an API.

Run from any directory: python3 /path/to/repo/src/t014/prepare_inputs.py
Only metadata uses GT; predicted answers come exclusively from stored model output.
"""

import argparse
from collections import Counter
from pathlib import Path

from common import DEFAULT_OUTPUT, ROOT, identity, read_rows, sample_id, sha256, unique_index, write_json, write_jsonl


def restore_without_consolidation(row):
    """Restore the last stored QA answer, then keep independent original postprocessing.

    T006 stores parsed answers, and retains the complete raw string when parsing returns
    type=original. It does not store recoverable raw strings for successfully parsed QA.
    No evidence, ledger facts, or GT are converted into a new answer here.
    """
    rounds = row.get("rounds", [])
    if not rounds:
        raise ValueError(f"No stored QA rounds for {identity(row)!r}")
    # A failed final call leaves the preceding successful QA answer unchanged in T006.
    successful = [rd for rd in rounds if "answer" in rd and "response_type" in rd]
    if not successful:
        answer, response_type = "", "no_response"
    else:
        answer, response_type = successful[-1]["answer"], successful[-1]["response_type"]
    last_ledger = (successful[-1].get("ledger") or {}) if successful else {}
    if (last_ledger.get("sufficiency") == "insufficient"
            and last_ledger.get("question_type") == "unanswerable_check"
            and response_type in ("not_answerable", "no_response", "")):
        # This is separate from consolidation, and is preserved for a one-component change.
        answer, response_type = "Not answerable", "not_answerable_confirmed"
    return answer, response_type


def prepare(t006_file, samples_file, baseline_file, baseline_eval, output_dir):
    traces = read_rows(t006_file)
    if any(row.get("skip") for row in traces):
        raise ValueError("T006 has skipped rows; resolve the intended subset before preparing")
    trace_index = unique_index(traces, "T006 trajectories")
    benchmark = unique_index(read_rows(samples_file), "benchmark")
    baseline = unique_index(read_rows(baseline_file), "R2 predictions")
    baseline_scores = unique_index(read_rows(baseline_eval), "R2 evaluations")
    required = set(trace_index)
    for label, index in (("benchmark", benchmark), ("R2 predictions", baseline), ("R2 evaluation", baseline_scores)):
        missing = required - set(index)
        if missing:
            raise ValueError(f"{label} is missing {len(missing)} exact pilot identities: {next(iter(missing))!r}")

    full, no_consolidation, baseline_subset, metadata = [], [], [], []
    for trace in traces:
        key = identity(trace)
        sample = benchmark[key]
        if trace.get("gt_answer") != sample.get("answer"):
            raise ValueError(f"GT answer mismatch for exact identity {key!r}")
        answer, response_type = restore_without_consolidation(trace)
        # No-consolidation may only change outputs that actually passed through consolidation.
        if trace.get("consolidation") is None and (answer != trace["final_answer"] or response_type != trace["response_type"]):
            raise ValueError(f"Unexpected non-consolidation output mismatch for {key!r}")
        item_input = {"doc_id": key[0], "question": key[1], "evidence_pages": list(key[2])}
        common = {"input": item_input, "sample_id": sample_id(key), "relevant_pages": trace.get("pages_used", [])}
        full.append({**common, "final_answer": trace["final_answer"], "response_type": trace["response_type"]})
        no_consolidation.append({**common, "final_answer": answer, "response_type": response_type})
        baseline_row = dict(baseline[key])
        baseline_row["input"] = item_input
        baseline_row["sample_id"] = sample_id(key)
        baseline_subset.append(baseline_row)
        final_qa = next((rd for rd in reversed(trace.get("rounds", [])) if "answer" in rd), {})
        metadata.append({
            **item_input, "sample_id": sample_id(key),
            "is_notanswerable_gt": sample.get("answer") == "Not answerable",
            "response_type": trace["response_type"],
            "no_consolidation_response_type": response_type,
            "last_qa_response_type": final_qa.get("response_type", "no_response"),
            "consolidation_attempted": trace.get("consolidation") is not None,
            "consolidation_succeeded": trace["response_type"] == "answer_consolidated",
            "prediction_changed": answer != trace["final_answer"],
            "n_pages": trace.get("n_pages"), "n_qa_calls": trace.get("n_qa_calls"),
        })

    output_dir = Path(output_dir)
    paths = {
        "full_predictions": output_dir / "t006_full_results.json",
        "no_consolidation_predictions": output_dir / "t006_no_consolidation_results.json",
        "baseline_subset_predictions": output_dir / "r2_t006_subset_results.json",
        "pilot_metadata": output_dir / "pilot_metadata.jsonl",
    }
    for label, rows in (("full_predictions", full), ("no_consolidation_predictions", no_consolidation), ("baseline_subset_predictions", baseline_subset)):
        write_json(paths[label], rows)
    write_jsonl(paths["pilot_metadata"], metadata)
    manifest = {
        "n": len(metadata), "answerable": sum(not row["is_notanswerable_gt"] for row in metadata),
        "not_answerable": sum(row["is_notanswerable_gt"] for row in metadata),
        "identity": "doc_id, question, sorted GT evidence_pages; no doc/question fallback",
        "sources": {label: {"path": str(Path(path).resolve()), "sha256": sha256(path)} for label, path in {
            "t006": t006_file, "benchmark": samples_file, "r2_predictions": baseline_file, "r2_evaluation": baseline_eval,
        }.items()},
        "outputs": {label: {"path": str(path.resolve()), "sha256": sha256(path)} for label, path in paths.items()},
        "response_types": dict(Counter(row["response_type"] for row in metadata)),
        "no_consolidation_response_types": dict(Counter(row["no_consolidation_response_type"] for row in metadata)),
        "consolidation_attempted": sum(row["consolidation_attempted"] for row in metadata),
        "consolidation_succeeded": sum(row["consolidation_succeeded"] for row in metadata),
        "changed_predictions": sum(row["prediction_changed"] for row in metadata),
        "limitations": [
            "Historical subset contains all NA and answerable multi-evidence questions, not the full benchmark.",
            "No-consolidation reuses identical generated QA/ledger trajectories; it does not isolate the controller's causal effect.",
            "All original non-consolidation postprocessing, including not_answerable_confirmed, is preserved.",
            "Successful QA raw responses were not stored; use their parsed stored answers. For original type, the stored answer is raw QA text.",
            "GT evidence pages identify the benchmark row only; they are not page selections or model inputs in these rejudging artifacts.",
        ],
    }
    write_json(output_dir / "input_manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--t006-file", type=Path, default=ROOT / "research/results/T006/sufficiency_results.jsonl")
    parser.add_argument("--samples-file", type=Path, default=ROOT / "data/MMLongBench/samples.json")
    parser.add_argument("--baseline-file", type=Path, default=ROOT / "research/results/T002/full_R2_results.json")
    parser.add_argument("--baseline-eval", type=Path, default=ROOT / "research/results/T002/full_R2_eval_gpt6luna.jsonl")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    manifest = prepare(args.t006_file, args.samples_file, args.baseline_file, args.baseline_eval, args.output_dir)
    print(f"Prepared {manifest['n']} exact pilot identities: A={manifest['answerable']}, NA={manifest['not_answerable']}")
    print(f"Consolidation attempts={manifest['consolidation_attempted']}, successes={manifest['consolidation_succeeded']}, changed predictions={manifest['changed_predictions']}")
    print(f"Saved {args.output_dir.resolve() / 'input_manifest.json'}")


if __name__ == "__main__":
    main()
