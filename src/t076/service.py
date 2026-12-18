"""Own the shared GPU1 reader for both T076 experiments."""

import argparse
import json
import os
import time
from pathlib import Path

from src.t053.runtime import MANIFEST, verify_weights
from src.t057 import service as owner
from src.t057.common import save, sha
from src.t075 import service as a3


OUT = a3.OUT.with_name("T076")
ART = a3.ART.with_name("T076")
PLAN = OUT / "service_plan.json"
CONFIG = a3.CONFIG | {"port": 8077, "max_model_len": 65536}
SERVICE_SECONDS = 90 * 60


def freeze():
    if PLAN.exists():
        raise FileExistsError(f"T076 service plan already exists: {PLAN}")
    inputs = (
        Path(__file__).resolve(), Path(a3.__file__).resolve(), Path(owner.__file__).resolve(),
        a3.ROOT / "src/t053/runtime.py", a3.ROOT / "src/t057/common.py", MANIFEST,
    )
    save(PLAN, {
        "services": {"reader": CONFIG},
        "service_seconds": SERVICE_SECONDS,
        "startup_seconds": 15 * 60,
        "deadline_unix": time.time() + SERVICE_SECONDS,
        "source_sha256": {str(path): sha(path) for path in inputs},
    })


def load_plan(path):
    plan = json.loads(Path(path).read_text())
    if plan["services"] != {"reader": CONFIG} or plan["service_seconds"] != SERVICE_SECONDS:
        raise ValueError("Unexpected T076 service configuration")
    for filename, expected in plan["source_sha256"].items():
        if sha(filename) != expected:
            raise ValueError(f"Frozen service dependency differs: {filename}")
    return plan, sha(path), OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["freeze", "serve"])
    if parser.parse_args().action == "freeze":
        freeze()
        return
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    os.environ["no_proxy"] = "127.0.0.1,localhost"
    owner.ART, owner.OUT = ART, OUT
    owner.load_plan, owner.command = load_plan, a3.command
    owner.child_environment = a3.environment
    owner.verify_model = lambda config: verify_weights()
    owner.serve("reader", PLAN)


if __name__ == "__main__":
    main()
