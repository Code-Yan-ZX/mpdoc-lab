"""Reparse complete frozen raw traces on CPU; never call or import model APIs.

Existing outputs are verified byte for byte without writes. Their first-run CPU
duration is retained on verification; no wall-clock timestamp enters artifacts.
Generation traces remain untouched, including every model request and response.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.t014.common import identity
from src.t017.engine import parse_final

VERSION = "reported_precision_rounding_v1"
MODE = "local_raw_reprojection_no_model_calls"
POLICIES = {"generic": "B", "constraint": "C"}
FINAL_PARSE_FIELDS = {"parse_valid", "parser_notes"}
CHANGED_TRACE_FIELDS = {"final", "final_answer", "revised", "final_call", "calls",
                        "config_sha256", "generation_config_sha256", "postprocess"}
OUTPUT_FILENAMES = {"config.json", "traces.jsonl", "B_predictions.jsonl", "C_predictions.jsonl", "reprojection.json"}


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha(path: Path) -> str:
    return _sha(path.read_bytes())


def _json(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def _jsonl(rows: list[dict]) -> bytes:
    return b"".join(_canonical(row) + b"\n" for row in rows)


def _payload(call: dict) -> dict:
    return {key: value for key, value in call.items() if key not in FINAL_PARSE_FIELDS}


def _identity_record(trace: dict) -> dict:
    doc_id, question, evidence = identity(trace)
    return {"doc_id": doc_id, "question": question, "evidence_pages": list(evidence)}


def _validate_source(config: dict, traces: list[dict], config_sha: str) -> list[str]:
    selected = config.get("selected_sample_ids", config.get("selected_ids"))
    if (not isinstance(selected, list) or not selected or not all(isinstance(sid, str) for sid in selected)
            or len(selected) != len(set(selected))):
        raise ValueError("Source configuration has no complete unique selected sample IDs")
    if config.get("mode") == MODE:
        raise ValueError("Use the preserved generation directory, not an already reprojected output")
    keys = [(trace["sample_id"], trace["policy"]) for trace in traces]
    if len(keys) != len(set(keys)) or set(keys) != {(sid, policy) for sid in selected for policy in POLICIES}:
        raise ValueError("Source must contain exactly one complete generic/constraint pair for every selected sample")
    for trace in traces:
        if trace.get("error") or trace.get("calls_incomplete"):
            raise ValueError("Source contains failed or incomplete traces")
        if trace.get("config_sha256") != config_sha:
            raise ValueError("Source trace does not bind the original generation config bytes")
        _identity_record(trace)
        if not isinstance(trace.get("calls"), list):
            raise ValueError("Source trace has no model-call list")
        finals = [call for call in trace["calls"] if call.get("stage") == "final"]
        if len(finals) != 1 or trace.get("final_call") != finals[0]:
            raise ValueError("Source must have exactly one final call equal to final_call")
        if not isinstance(finals[0].get("raw"), str):
            raise ValueError("Source final call has no preserved raw response")
        for key in ("final", "final_answer", "revised", "final_pages", "new_pages", "baseline_answer", "input"):
            if key not in trace:
                raise ValueError(f"Missing terminal source trace field: {key}")
    return selected


def reproject(source: Path, output: Path) -> dict:
    started = time.process_time()
    source, output = Path(source).resolve(), Path(output).absolute()
    if source == output.resolve():
        raise ValueError("Source and output must be different directories")
    if output.is_symlink():
        raise ValueError("Output directory must not be a symlink")
    config_path, traces_path = source / "config.json", source / "traces.jsonl"
    config_bytes, traces_bytes = config_path.read_bytes(), traces_path.read_bytes()
    source_config_sha, source_traces_sha = _sha(config_bytes), _sha(traces_bytes)
    generation_config = json.loads(config_bytes)
    if traces_bytes and not traces_bytes.endswith(b"\n"):
        raise ValueError("Source JSONL has no terminal newline; it may still have a writer")
    traces = [json.loads(line) for line in traces_bytes.splitlines() if line.strip()]
    selected = _validate_source(generation_config, traces, source_config_sha)
    if not isinstance(generation_config.get("source_sha256"), dict):
        raise ValueError("Source configuration has no generation source fingerprints")

    config = deepcopy(generation_config)
    config.update(generation_source_sha256=deepcopy(generation_config["source_sha256"]),
        generation_config_sha256=source_config_sha, generation_traces_sha256=source_traces_sha,
        generation_directory=str(source),
        source_sha256={path: _file_sha(ROOT / path) for path in generation_config["source_sha256"]},
        postprocessing_source_sha256={str(path.relative_to(ROOT)): _file_sha(path) for path in
            (Path(__file__).resolve(), ROOT / "src/t017/engine.py")},
        mode=MODE, postprocessing_version=VERSION)
    output_config_bytes = _json(config)
    output_config_sha = _sha(output_config_bytes)

    changed, details = [], []
    for original in traces:
        trace = deepcopy(original)
        final = parse_final(original["final_call"]["raw"], original["final_pages"],
                            original["new_pages"], original["baseline_answer"])
        trace.update(final=final, final_answer=final["answer"], revised=final["revised"],
                     generation_config_sha256=source_config_sha, config_sha256=output_config_sha,
                     postprocess={"version": VERSION, "source_trace_sha256": _sha(_canonical(original)),
                                  "model_calls_added": 0})
        trace["final_call"].update(parse_valid=final["parse_valid"], parser_notes=final["parser_notes"])
        final_index = next(i for i, call in enumerate(trace["calls"]) if call["stage"] == "final")
        trace["calls"][final_index].update(parse_valid=final["parse_valid"], parser_notes=final["parser_notes"])

        # These comparisons cover full raw strings and all request/cost fields,
        # not merely a selected set of hashes or intended preservation.
        if {key: value for key, value in trace.items() if key not in CHANGED_TRACE_FIELDS} != {
                key: value for key, value in original.items() if key not in CHANGED_TRACE_FIELDS}:
            raise AssertionError("Reprojection changed an untouched trajectory field")
        if _payload(trace["final_call"]) != _payload(original["final_call"]):
            raise AssertionError("Reprojection changed the original final-call payload")
        for before, after in zip(original["calls"], trace["calls"]):
            if (before["stage"] == "final" and _payload(before) != _payload(after)) or (
                    before["stage"] != "final" and before != after):
                raise AssertionError("Reprojection changed model-call payload/cost/provenance")
        if _identity_record(trace) != _identity_record(original):
            raise AssertionError("Reprojection changed full sample identity")
        metadata_changed = (original["final"] != final or original["final_call"] != trace["final_call"]
                            or original["revised"] != trace["revised"])
        details.append({"sample_id": trace["sample_id"], "policy": trace["policy"],
            "source_identity": _identity_record(original), "output_identity": _identity_record(trace),
            "source_trace_sha256": _sha(_canonical(original)), "output_trace_sha256": _sha(_canonical(trace)),
            "source_answer_sha256": _sha(_canonical(original["final_answer"])),
            "output_answer_sha256": _sha(_canonical(trace["final_answer"])),
            "answer_changed": original["final_answer"] != trace["final_answer"],
            "metadata_changed": metadata_changed,
            "final_parser_metadata_changed": any(original["final_call"].get(key) != trace["final_call"].get(key)
                                                 for key in FINAL_PARSE_FIELDS),
            "source_revised": original["revised"], "output_revised": trace["revised"],
            "model_call_payloads_unchanged": True, "untouched_trajectory_fields_unchanged": True})
        changed.append(trace)

    payloads = {"config.json": output_config_bytes, "traces.jsonl": _jsonl(changed)}
    lookup = {(trace["sample_id"], trace["policy"]): trace for trace in changed}
    for policy, arm in POLICIES.items():
        ordered = [lookup[sid, policy] for sid in selected]
        payloads[f"{arm}_predictions.jsonl"] = _jsonl([{"sample_id": trace["sample_id"], "input": trace["input"],
            "final_answer": trace["final_answer"], "error": trace.get("error")} for trace in ordered])
    report = {"mode": MODE, "version": VERSION, "source_directory": str(source),
        "source_config_sha256": source_config_sha, "source_traces_sha256": source_traces_sha,
        "output_config_sha256": output_config_sha, "output_traces_sha256": _sha(payloads["traces.jsonl"]),
        "output_predictions_sha256": {name: _sha(data) for name, data in payloads.items() if name.endswith("_predictions.jsonl")},
        "n_samples": len(selected), "n_traces": len(changed),
        "answer_changes": sum(row["answer_changed"] for row in details),
        "metadata_changes": sum(row["metadata_changed"] for row in details),
        "final_parser_metadata_changes": sum(row["final_parser_metadata_changed"] for row in details),
        "model_calls_added": 0, "model_call_payloads_unchanged": True,
        "untouched_trajectory_fields_unchanged": True, "identities_unchanged": True,
        "cpu_seconds": round(time.process_time() - started, 6), "details": details}

    if output.exists() and any(output.iterdir()):
        if not OUTPUT_FILENAMES.issubset({path.name for path in output.iterdir()}):
            raise FileExistsError("Existing output is incomplete; preserve it and choose a new output directory")
        previous = json.loads((output / "reprojection.json").read_bytes())
        duration = previous.get("cpu_seconds")
        if type(duration) not in (int, float) or not math.isfinite(duration) or duration < 0:
            raise ValueError("Existing reprojection has no valid first-run CPU duration")
        report["cpu_seconds"] = duration
    payloads["reprojection.json"] = _json(report)
    if _file_sha(config_path) != source_config_sha or _file_sha(traces_path) != source_traces_sha:
        raise ValueError("Generation source changed while reprojecting; wait for terminal state")

    if output.exists() and any(output.iterdir()):
        for name, data in payloads.items():
            if (output / name).read_bytes() != data:
                raise FileExistsError(f"Existing output differs; refusing to overwrite: {output / name}")
        return report
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".reprojection-", dir=output.parent))
    try:
        for name, data in payloads.items():
            (staging / name).write_bytes(data)
        if output.exists():
            output.rmdir()  # Refuses if anything appeared concurrently.
        staging.rename(output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = reproject(args.source, args.output)
    print(json.dumps({key: report[key] for key in ("mode", "n_samples", "n_traces", "answer_changes",
        "metadata_changes", "model_calls_added", "cpu_seconds")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
