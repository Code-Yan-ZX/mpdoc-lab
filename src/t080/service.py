"""Own the bounded local Qwen3.5-9B reader for T080."""

import argparse
import json
import os
from pathlib import Path
import time

from src.t053 import runtime
from src.t057 import service as owner
from src.t057.common import save, sha
from src.t075 import service as t075
from src.t077 import service as t077
from src.t079 import service as t079


ROOT = t079.ROOT
OUT = ROOT / "research/results/T080"
ART = ROOT.parent / "artifacts/T080"
PORT = 8080
CONFIG = t079.CONFIG | {"gpu": 2, "port": PORT}
SERVICE_SECONDS = 2 * 60 * 60


def load_plan(path):
    plan = json.loads(path.read_bytes())
    for filename, expected in plan["source_sha256"].items():
        if sha(filename) != expected:
            raise RuntimeError(f"Service dependency changed: {filename}")
    return plan, sha(path), OUT


def verify_checkpoint(config):
    """Reuse a full digest only while every checkpoint file remains older than that verifiable receipt."""
    previous = t079.ART / "services/reader/model_verification.json"
    manifest = runtime.MANIFEST
    model = Path(config["model_path"]).resolve(strict=True)
    try:
        saved = json.loads(previous.read_bytes())
        cutoff = previous.stat().st_mtime_ns
        if (saved["status"] != "PASS" or Path(saved["manifest"]).resolve() != manifest.resolve()
                or saved["manifest_sha256"] != sha(manifest) or manifest.stat().st_ctime_ns > cutoff):
            return runtime.verify_weights()
        prior_files = {record["path"]: record for record in saved["checks"]}
        fresh = []
        for line in manifest.read_text().splitlines():
            name, size, expected = line.rsplit(" ", 2)
            filename = (model / name).resolve(strict=True)
            stat = filename.stat()
            match = {"path": str(filename), "bytes": int(size), "sha256": expected}
            if (model not in filename.parents or prior_files.get(str(filename)) != match
                    or stat.st_size != int(size) or max(stat.st_mtime_ns, stat.st_ctime_ns) > cutoff):
                return runtime.verify_weights()
            fresh.append(match | {"mtime_ns": stat.st_mtime_ns, "ctime_ns": stat.st_ctime_ns,
                                  "device": stat.st_dev, "inode": stat.st_ino})
        if len(fresh) != 17 or len({f["path"] for f in fresh}) != len(prior_files) or len(prior_files) != 17:
            return runtime.verify_weights()
    except (OSError, KeyError, TypeError, ValueError):
        return runtime.verify_weights()
    return {
        "status": "PASS", "verification_mode": "recent_full_digests_with_fresh_path_size_and_stat_checks",
        "manifest": str(manifest), "manifest_sha256": saved["manifest_sha256"],
        "prior_full_receipt": str(previous), "prior_full_receipt_sha256": sha(previous),
        "prior_full_receipt_mtime_ns": cutoff, "checked_unix": time.time(), "checks": fresh,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", default="reader")
    args = parser.parse_args()
    if not args.owner.isidentifier():
        parser.error("Owner must be an identifier")
    path = OUT / "services" / args.owner / "plan.json"
    if path.exists():
        raise FileExistsError(path)
    sources = (Path(__file__).resolve(), runtime.MANIFEST,
               *(Path(module.__file__) for module in (owner, runtime, t075, t077, t079)))
    save(path, {
        "services": {args.owner: CONFIG},
        "deadline_unix": time.time() + SERVICE_SECONDS,
        "service_seconds": SERVICE_SECONDS,
        "startup_seconds": 30 * 60,
        "source_sha256": {str(source): sha(source) for source in sources},
    })
    os.environ.update(NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
    owner.ART, owner.OUT = ART, OUT
    owner.load_plan, owner.command = load_plan, t077.command
    owner.child_environment = t075.environment
    owner.verify_model = verify_checkpoint
    owner.serve(args.owner, path)


if __name__ == "__main__":
    main()
