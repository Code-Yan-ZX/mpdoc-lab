"""Reconstruct frozen T089 header observations from public PDFs and chosen rows."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing
from pathlib import Path
from time import perf_counter

import pymupdf
import torch

from src.t087 import binding, evidence
from src.t088 import study as reader
from src.t089 import study as rows


PREVIOUS = Path("research/results/T089")
OUT = Path("research/results/T090")
MODELS = {}


def split_inputs():
    datasets = [
        ("development", PREVIOUS / "cohort_input.jsonl", PREVIOUS / "independent/predictions.jsonl", 4),
        ("locked", PREVIOUS / "cohort_remainder/cohort_input.jsonl", PREVIOUS / "full_remainder/predictions.jsonl", 3),
    ]
    output = {}
    for split, public, old, threads in datasets:
        cases = binding.keyed(binding.read_rows(public))
        prediction = binding.keyed(binding.read_rows(old))
        if cases.keys() != prediction.keys() or output.keys() & cases.keys():
            raise ValueError("Expected aligned, disjoint documents")
        output.update({key: {"public": case, "previous": prediction[key]["arms"]["native_caption"],
                             "source_partition": split, "threads": threads}
                       for key, case in cases.items()})
    return output, datasets


def initialize():
    torch.set_num_threads(3)
    MODELS.update(detector=evidence.load_model(evidence.DETECT, evidence.WEIGHTS_SHA256),
                  structure=evidence.load_model(evidence.STRUCTURE))


def run_case(record):
    torch.set_num_threads(record["threads"])
    started = perf_counter()
    public = record["public"]
    frozen = record["previous"]
    with torch.inference_mode():
        current = evidence.build(public, MODELS["detector"], MODELS["structure"])
        chosen = frozen["case"]
        if current["row"] != chosen["row"] or current["target_part"] != chosen["target_part"]:
            if chosen["row"] is None:
                raise ValueError(f"Previously missing row is no longer missing: {public['id']}")
            with pymupdf.open(public["pdf"]) as document:
                current, _ = rows.HeaderPolicy(MODELS["structure"]).reseed(
                    current, document, (chosen["target_part"], chosen["row"], "frozen_T089_row"))
        else:
            current["header_views"] = evidence.paid_views(current)["views"]
        frozen_views = binding._header_views(current)
        current_result = reader.predict(current, ("baseline", "top_pad_multiline"))
        additional = current_result["supplemental"]["top_pad_multiline"]["views"]
        result = current_result["arms"]["top_pad_multiline"]
        views = frozen_views + additional
        replay = {"status": "exact" if result == frozen["prediction"] else "different",
                  "same_ids": result["candidate_ids"] == frozen["prediction"]["candidate_ids"],
                  "recomputed_baseline": result,
                  "baseline_cost": {"initial": current_result["initial_cost"],
                                    "additional": current_result["supplemental"]["top_pad_multiline"]["cost"]}}
        case = {key: current[key] for key in ("id", "pdf", "pdf_sha256", "table", "row_label",
                                             "roles", "row", "target_part", "common")}
        original_ids = {view["id"] for view in views}
        if len(original_ids) != len(views):
            raise ValueError("View identity collision")
        return {"id": public["id"], "case": case, "views": views, "original_count": len(frozen_views),
                "baseline": frozen["prediction"], "replay": replay,
                "source_partition": record["source_partition"], "wall_seconds": perf_counter() - started}


def export(folder, checkpoints, cases, development_only):
    chosen = [key for key, row in cases.items() if not development_only or row["source_partition"] == "development"]
    rows = [json.loads((checkpoints / f"{key}.json").read_text(encoding="utf-8")) for key in chosen]
    destination = folder / ("observations_development.jsonl" if development_only else "observations.jsonl")
    binding.write_rows(destination, rows)
    receipt = {"docs": len(rows), "path": str(destination), "sha256": binding.digest(destination),
               "nonidentical": [row["id"] for row in rows if row["replay"]["status"] != "exact"],
               "discordant_numeric_ids": [row["id"] for row in rows if not row["replay"]["same_ids"]]}
    print(json.dumps(receipt, ensure_ascii=False), flush=True)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    cases, datasets = split_inputs()
    folder = args.out
    checkpoints = folder / "observed_checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    sources = [file for _, public, raw, _ in datasets for file in (public, raw)]
    sources += [Path(__file__)] + [Path(module.__file__) for module in (binding, evidence, reader, rows)]
    hashes = {str(path): binding.digest(path) for path in sources}
    contract = folder / "replay_contract.json"
    if contract.exists():
        if json.loads(contract.read_text(encoding="utf-8"))["sources"] != hashes:
            raise ValueError("Resume under the same frozen evidence contract")
    else:
        binding.write_json(contract, {"sources": hashes, "workers": args.workers,
                                      "public_only": True, "no_answer_model_calls": True})
    receipts, started = {}, perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize) as pool:
        for split, *_ in datasets:
            active = {key: row for key, row in cases.items() if row["source_partition"] == split}
            pending = {pool.submit(run_case, row): key for key, row in active.items()
                       if not (checkpoints / f"{key}.json").exists()}
            complete = len(active) - len(pending)
            for job in as_completed(pending):
                expected = pending[job]
                try:
                    result = job.result()
                except Exception:
                    print(f"Unresolved evidence reconstruction for {expected}", flush=True)
                    raise
                if result["id"] != expected:
                    raise ValueError("Unexpected worker document identity")
                scratch = checkpoints / f"{expected}.json.tmp"
                evidence.write_json(scratch, result)
                scratch.replace(checkpoints / f"{expected}.json")
                complete += 1
                if complete % 20 == 0 or complete == len(active):
                    print(f"{split}: {complete}/{len(active)}", flush=True)
            if split == "development" and not (folder / "observations_development.jsonl").exists():
                receipts["development"] = export(folder, checkpoints, cases, True)
    receipts["all"] = export(folder, checkpoints, cases, False)
    binding.write_json(folder / "replay_execution.json", receipts | {"seconds": perf_counter() - started})


if __name__ == "__main__":
    main()
