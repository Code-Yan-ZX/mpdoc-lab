"""Run the frozen row study on public PDFs with independent, resumable CPU workers."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import torch

from src.t087 import binding, evidence
from src.t088 import reader, study as header
from src.t089 import anchor, cells, focused, study


MODELS = {}


def initialize(threads, arms):
    torch.set_num_threads(threads)
    MODELS.update({
        "detector": evidence.load_model(evidence.DETECT, evidence.WEIGHTS_SHA256),
        "structure": evidence.load_model(evidence.STRUCTURE),
        "arms": arms,
    })


def execute(case):
    started = perf_counter()
    with torch.inference_mode():
        source = evidence.build(case, MODELS["detector"], MODELS["structure"])
        paid = evidence.paid_views(source)
        row = study.predict(source | {"header_views": paid["views"]}, MODELS["arms"],
                            study.HeaderPolicy(MODELS["structure"]), MODELS["detector"])
    return row | {
        "upstream": {"status": source["status"], "wall_seconds": perf_counter() - started,
                     "indexed_pages": source["common"]["indexed_pages"],
                     "detector_pages": len(source["common"]["detector_pages"]),
                     "preview_pixels": source["common"]["header_preview_pixels"]},
    }


def run(args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = output / "per_pdf"
    checkpoints.mkdir(exist_ok=True)
    case_ids = [case["id"] for case in binding.read_rows(args.input)]
    if not case_ids or len(set(case_ids)) != len(case_ids):
        raise ValueError("Expected unique, nonempty public identifiers")
    cases = binding.keyed(binding.read_rows(args.input))
    if not all(set(case) == {"id", "pdf", "pdf_sha256", "table", "row_label", "roles"} for case in cases.values()):
        raise ValueError("Expected the public question/PDF projection")
    files = [args.input, Path(__file__)]
    files += [Path(module.__file__) for module in (study, evidence, binding, header, reader, anchor, cells, focused)]
    identity = {
        "inputs": {str(file): binding.digest(file) for file in files},
        "arms": args.arms, "n": len(cases), "threads": args.threads, "workers": args.workers,
        "fixed_header_arm": study.HEADER_ARM, "new_answer_model_calls": 0,
        "assets": {"detector_weights": evidence.WEIGHTS_SHA256,
                   "structure_weights": evidence.sha(evidence.STRUCTURE / "model.safetensors")},
    }
    contract = output / "run_contract.json"
    if contract.exists():
        if json.loads(contract.read_text(encoding="utf-8")) != identity:
            raise ValueError("Resume requires the same frozen source and settings")
    else:
        binding.write_json(contract, identity)
    raw = output / "predictions.jsonl"
    if raw.exists():
        raise FileExistsError(f"Predictions already finalized: {raw}")
    started = perf_counter()
    unresolved = [case for key, case in cases.items() if not (checkpoints / f"{key}.json").is_file()]
    completed = len(cases) - len(unresolved)
    print(f"Opening {len(cases)} PDFs, {completed} complete checkpoints", flush=True)
    if unresolved:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize, initargs=(args.threads, args.arms)) as pool:
            jobs = {pool.submit(execute, case): case["id"] for case in unresolved}
            for task in as_completed(jobs):
                key = jobs[task]
                try:
                    row = task.result()
                except Exception:
                    print(f"Unresolved execution failure on {key}", flush=True)
                    raise
                if row["id"] != key:
                    raise ValueError("Unexpected ID")
                temporary = checkpoints / f"{key}.json.tmp"
                evidence.write_json(temporary, row)
                temporary.replace(checkpoints / f"{key}.json")
                completed += 1
                if completed % 5 == 0 or completed == len(cases):
                    print(f"{completed}/{len(cases)} completed", flush=True)
    def records():
        for key in cases:
            record = json.loads((checkpoints / f"{key}.json").read_text(encoding="utf-8"))
            if record["id"] != key:
                raise ValueError(f"Wrong checkpoint identity {key}")
            yield record
    binding.write_rows(raw, records())
    costs = Counter()
    statuses = Counter()
    for row in records():
        observation = row["upstream"]
        statuses[observation["status"]] += 1
        costs.update({key: value for key, value in observation.items() if key != "status"})
    binding.write_json(output / "freeze.json", identity | {
        "predictions_sha256": binding.digest(raw), "wall_seconds_this_invocation": perf_counter() - started,
        "prior_completed": len(cases) - len(unresolved), "upstream_cost_sums": costs, "upstream_status": statuses,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--arms", nargs="+", choices=study.ARMS, default=["baseline", "native_caption"])
    args = parser.parse_args()
    if min(args.workers, args.threads) < 1 or "baseline" not in args.arms:
        parser.error("positive worker settings and baseline required")
    run(args)


if __name__ == "__main__":
    main()
