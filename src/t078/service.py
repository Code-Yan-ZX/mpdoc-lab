"""Run a bounded Qwen3.5-9B reader using the existing model supervisor."""

import argparse
import json
import os
from pathlib import Path
import time

from src.t053.runtime import MANIFEST, verify_weights
from src.t057 import service as owner
from src.t057.common import save, sha
from src.t075 import service as a3
from src.t077.service import command


ROOT = a3.ROOT
OUT = ROOT / "research/results/T078"
ART = ROOT.parent / "artifacts/T078"
PORT = 8078
CONFIG = a3.CONFIG | {
    "gpu": 0, "port": PORT, "max_model_len": 65536,
    "kv_cache_memory_bytes": 4 * 1024**3, "max_num_seqs": 8,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", default="reader")
    args = parser.parse_args()
    if not args.owner.isidentifier():
        parser.error("Owner must be an identifier")
    os.environ.update(NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    path = OUT / "services" / args.owner / "plan.json"
    if path.exists():
        raise FileExistsError(path)
    save(path, {
        "services": {args.owner: CONFIG}, "deadline_unix": time.time() + 120 * 60,
        "service_seconds": 120 * 60, "startup_seconds": 900,
        "source_sha256": {str(p): sha(p) for p in (
            Path(__file__).resolve(), Path(owner.__file__), Path(a3.__file__), MANIFEST,
        )},
    })

    def load_plan(plan_path):
        plan = json.loads(plan_path.read_bytes())
        for filename, expected in plan["source_sha256"].items():
            if sha(filename) != expected:
                raise RuntimeError(f"Service dependency changed: {filename}")
        return plan, sha(plan_path), OUT

    owner.ART, owner.OUT = ART, OUT
    owner.load_plan, owner.command = load_plan, command
    owner.child_environment = a3.environment
    owner.verify_model = lambda cfg: verify_weights()
    owner.serve(args.owner, path)


if __name__ == "__main__":
    main()
