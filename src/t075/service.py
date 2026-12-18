"""Run the historical A3 vLLM configuration on the shared GPU1."""

import argparse
import json
import os
import time
from pathlib import Path

from src.t053.runtime import MANIFEST, MODEL, PYTHON, verify_weights
from src.t057 import service as owner
from src.t057.common import save, sha


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T075"
ART = ROOT.parent / "artifacts/T075"
PLAN = OUT / "service_plan.json"
SERVICE_SECONDS = 90 * 60
CONFIG = {
    "gpu": 1,
    "port": 8075,
    "python": str(PYTHON),
    "model_path": str(MODEL),
    "model_alias": "docmemo-model",
    "max_model_len": 32768,
    "memory": 0.55,
}


def command(config):
    return [
        config["python"], "-m", "vllm.entrypoints.openai.api_server",
        "--model", config["model_path"], "--served-model-name", config["model_alias"],
        "--host", "127.0.0.1", "--port", str(config["port"]),
        "--max-model-len", str(config["max_model_len"]),
        "--gpu-memory-utilization", str(config["memory"]), "--trust-remote-code",
    ]


def freeze():
    if PLAN.exists():
        raise FileExistsError(f"Service plan already exists: {PLAN}")
    now = time.time()
    source_files = [
        Path(__file__).resolve(), Path(owner.__file__).resolve(),
        ROOT / "src/t053/runtime.py", ROOT / "src/t057/common.py",
        ROOT / "research/results/T010/logs/vllm_server_gpu1.log", MANIFEST,
    ]
    save(PLAN, {
        "services": {"reader": CONFIG}, "deadline_unix": now + SERVICE_SECONDS,
        "service_seconds": SERVICE_SECONDS, "startup_seconds": 20 * 60,
        "source_sha256": {str(p): sha(p) for p in source_files},
    })


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    if plan["services"] != {"reader": CONFIG} or plan["service_seconds"] != SERVICE_SECONDS:
        raise ValueError("Unexpected service configuration")
    for filename, expected in plan["source_sha256"].items():
        if sha(filename) != expected:
            raise ValueError(f"Frozen service dependency differs: {filename}")
    return plan, sha(path), OUT


def environment(config):
    env = original_environment(config)
    env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", VLLM_USE_FLASHINFER_SAMPLER="0")
    return env


original_environment = owner.child_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "serve"])
    args = parser.parse_args()
    if args.action == "freeze":
        freeze()
        return
    # T057 does its CPU health probe from this process.
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"
    owner.ART, owner.OUT = ART, OUT
    owner.load_plan, owner.command = load_plan, command
    owner.child_environment = environment
    owner.verify_model = lambda config: verify_weights()
    owner.serve("reader", PLAN)


if __name__ == "__main__":
    main()
