"""Own the Qwen3.5-9B reader for the T079 counting study."""

import argparse
import json
import os
from pathlib import Path
import time

from src.t053 import runtime
from src.t057 import service as owner
from src.t057.common import save, sha
from src.t075 import service as a3
from src.t077 import service as t077
from src.t078 import service as t078


ROOT = a3.ROOT
OUT = ROOT / "research/results/T079"
ART = ROOT.parent / "artifacts/T079"
PORT = 8079
CONFIG = t078.CONFIG | {"gpu": 0, "port": PORT}
SERVICE_SECONDS = 2 * 60 * 60


def load_plan(path):
    plan = json.loads(path.read_bytes())
    for filename, expected in plan["source_sha256"].items():
        if sha(filename) != expected:
            raise RuntimeError(f"Service dependency changed: {filename}")
    return plan, sha(path), OUT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", default="reader")
    args = parser.parse_args()
    if not args.owner.isidentifier():
        parser.error("Owner must be an identifier")
    path = OUT / "services" / args.owner / "plan.json"
    if path.exists():
        raise FileExistsError(path)
    modules = (owner, runtime, a3, t077, t078)
    sources = (Path(__file__).resolve(), runtime.MANIFEST, *(Path(mod.__file__) for mod in modules))
    save(path, {
        "services": {args.owner: CONFIG},
        "deadline_unix": time.time() + SERVICE_SECONDS,
        "service_seconds": SERVICE_SECONDS,
        "startup_seconds": 900,
        "source_sha256": {str(p): sha(p) for p in sources},
    })
    os.environ.update(NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    owner.ART, owner.OUT = ART, OUT
    owner.load_plan, owner.command = load_plan, t077.command
    owner.child_environment = a3.environment
    owner.verify_model = lambda config: runtime.verify_weights()
    owner.serve(args.owner, path)


if __name__ == "__main__":
    main()
