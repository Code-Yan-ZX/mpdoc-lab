"""Unscored SDP working configuration with the page cap and outer retry removed.

This entry preserves the T021 SDP adapter and worker. It changes only the two
agent settings named below; result and physical-request paths are isolated.
The default invocation describes the configuration without importing an API
client, loading an encoder, or executing a sample. Run in a fresh process.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[2]
WORKING_ROOT = ROOT / "research/results/T026/working_runs"
ARTIFACT_ROOT = Path("/home/yzx/doct/artifacts/T026/working_runs")
DEFAULT_OUTPUT = WORKING_ROOT / "uncapped_single_attempt/sdp"
OVERRIDES = {"max_pages": 0, "max_call_retries": 1}
VARIANT_ID = "sdp_working_uncapped_single_attempt"


def validate_output(path):
    """Confine result writes to a separately named T026 work run."""
    resolved = Path(path).resolve()
    # A symlink in the designated work root must not turn it into an old
    # result directory. ROOT is already resolved from this source file.
    expected = WORKING_ROOT.absolute()
    if resolved.name != "sdp" or resolved.parent.parent != expected:
        raise ValueError(
            "output-dir must be research/results/T026/working_runs/<run_id>/sdp; "
            "historical result directories are read-only"
        )
    return resolved


def artifact_dir(output_dir):
    output_dir = validate_output(output_dir)
    target = (ARTIFACT_ROOT / output_dir.parent.name).absolute()
    if target.resolve() != target:
        raise ValueError("Working artifact path must not traverse a symlink")
    return target


def override_args(original_args, method, *args, **kwargs):
    if method != "sdp":
        raise ValueError("The working entry only runs method=sdp")
    result = original_args(method, *args, **kwargs)
    for key, value in OVERRIDES.items():
        setattr(result, key, value)
    return result


def describe(endpoint="http://127.0.0.1:8044/v1", output_dir=DEFAULT_OUTPUT):
    # This module's top level is standard-library only. _load(), which imports
    # model/agent packages, is deliberately never reached by a description.
    from src.t021 import baselines

    output_dir = validate_output(output_dir)
    old = baselines._args("sdp", endpoint, "docmemo-model", 16384, 20261021)
    new = override_args(baselines._args, "sdp", endpoint, "docmemo-model", 16384, 20261021)
    changed = {
        key: {"historical": vars(old)[key], "working": vars(new)[key]}
        for key in vars(old) if vars(old)[key] != vars(new)[key]
    }
    if set(changed) != set(OVERRIDES):
        raise RuntimeError("Working arguments changed outside the two authorized settings")
    return {
        "variant_id": VARIANT_ID,
        "status": "configuration_only_unscored",
        "method": "sdp",
        "worker": "src.t021.worker.main",
        "adapter": "src.t021.baselines.run_one",
        "changed_agent_settings": changed,
        "args": vars(new),
        "seed_note": "Description example only; worker preserves 20261021 + dataset_index",
        "output_dir": str(output_dir),
        "artifact_root": str(artifact_dir(output_dir)),
        "historical_results_applicable": False,
        "removed_retry_scope": "outer Retriever/Reasoning loops; one total attempt per call",
        "uncapped_scope": "no ReasoningAgent max_pages slice; model/context limits still apply",
        "not_a_new_method": True,
    }


@contextmanager
def working_runtime(output_dir):
    """Patch only process-local arguments and output roots, then restore them."""
    from src.t021 import baselines, transport, worker

    if baselines._METHOD is not None:
        raise RuntimeError("Use this working configuration in a fresh worker process")
    target = artifact_dir(output_dir)
    old_args, old_transport_art, old_worker_art = baselines._args, transport.ART, worker.ART
    baselines._args = lambda method, *a, **kw: override_args(old_args, method, *a, **kw)
    transport.ART = target
    worker.ART = target
    try:
        yield worker
    finally:
        baselines._args = old_args
        transport.ART = old_transport_art
        worker.ART = old_worker_art


def execute(samples, output_dir, endpoint, limit=None):
    """Explicit future run entry; this task never invokes it with a real worker."""
    output_dir = validate_output(output_dir)
    if not Path(samples).is_file():
        raise ValueError("samples must be an existing prepared T021-format file")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    config = describe(endpoint, output_dir)
    # A separate receipt prevents resuming an unrelated working configuration.
    output_dir.mkdir(parents=True, exist_ok=True)
    if any((output_dir / name).is_symlink() for name in
           ("working_config.json", "results.jsonl", "samples.jsonl", "requests.jsonl")):
        raise ValueError("Working result files must not be symlinks into historical results")
    config_path = output_dir / "working_config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Existing output configuration does not match this working variant")
    else:
        if (output_dir / "results.jsonl").exists():
            raise ValueError("Refusing to resume results without a working configuration receipt")
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
    argv = ["sdp-working", "--method", "sdp", "--samples", str(Path(samples).resolve()),
            "--output-dir", str(output_dir), "--endpoint", endpoint]
    if limit is not None:
        argv.extend(["--limit", str(limit)])
    previous_argv = sys.argv
    try:
        with working_runtime(output_dir) as worker:
            sys.argv = argv
            worker.main()
    finally:
        sys.argv = previous_argv


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--describe", action="store_true", help="show configuration only (default)")
    mode.add_argument("--run", action="store_true", help="explicitly execute the existing SDP worker")
    parser.add_argument("--samples", type=Path, help="prepared T021-format samples; required for --run")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8044/v1")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args(argv)
    if args.run:
        if args.samples is None:
            parser.error("--run requires --samples")
        execute(args.samples, args.output_dir, args.endpoint, args.limit)
    else:
        print(json.dumps(describe(args.endpoint, args.output_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
