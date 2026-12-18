"""Own the single shared GPU1 reader for the T077 paired evaluations."""

import argparse
import json
import os
from pathlib import Path
import time

from src.t053.runtime import MANIFEST, verify_weights
from src.t057 import service as owner
from src.t057.common import save, sha
from src.t075 import service as a3
from src.t076.service import CONFIG as T076_CONFIG


ROOT = a3.ROOT
OUT = ROOT / "research/results/T077"
ART = ROOT.parent / "artifacts/T077"
PLAN = OUT / "service_plan.json"
CONFIG = T076_CONFIG | {"kv_cache_memory_bytes": 4 * 1024**3, "max_num_seqs": 8}


def command(config):
    return a3.command(config) + ["--kv-cache-memory-bytes", str(config["kv_cache_memory_bytes"]),
                                 "--max-num-seqs", str(config["max_num_seqs"])]


def freeze(deadline):
    if PLAN.exists():
        raise FileExistsError(PLAN)
    if not 600 < deadline - time.time() <= 12 * 3600:
        raise ValueError("Expected a remaining budget within the authorized 12 hours")
    inputs = (Path(__file__).resolve(), Path(a3.__file__), Path(owner.__file__),
              ROOT / "src/t053/runtime.py", ROOT / "src/t057/common.py", MANIFEST)
    save(PLAN, {
        "services": {"reader": CONFIG},
        "service_seconds": 12 * 3600,
        "startup_seconds": 900,
        "deadline_unix": deadline,
        "source_sha256": {str(path): sha(path) for path in inputs},
    })


def load_plan(path):
    plan = json.loads(path.read_text())
    if plan["services"] != {"reader": CONFIG} or plan["service_seconds"] != 12 * 3600:
        raise ValueError("Unexpected T077 service configuration")
    for filename, expected in plan["source_sha256"].items():
        if sha(filename) != expected:
            raise ValueError(f"Frozen service dependency differs: {filename}")
    return plan, sha(path), OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("freeze").add_argument("--deadline", type=float, required=True)
    sub.add_parser("serve")
    args = parser.parse_args()
    if args.action == "freeze":
        freeze(args.deadline)
        return

    os.environ.update(NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    owner.ART, owner.OUT = ART, OUT
    owner.load_plan, owner.command = load_plan, command
    owner.child_environment = a3.environment
    owner.verify_model = lambda config: verify_weights()
    owner.serve("reader", PLAN)


if __name__ == "__main__":
    main()
