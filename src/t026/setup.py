"""Capture/verify prior tracked assets without changing any baseline files."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T026"
SNAPSHOT = OUT / "baseline_snapshot.json"
SHARED = {"README.md", "research/STATUS.md", "research/USER_DIRECTIVES.md",
          "research/reports/EXPERIMENT_REVIEW.md"}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capture():
    if SNAPSHOT.exists():
        return verify()
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    files = {}
    for name in tracked:
        if name and name not in SHARED and not name.startswith(("src/t026/", "research/results/T026/")):
            path = ROOT / name
            if path.is_file():
                files[name] = {"sha256": sha(path), "bytes": path.stat().st_size}
    untracked = subprocess.check_output(
        ["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=ROOT
    ).decode().split("\0")
    old_untracked = {}
    for name in untracked:
        if name.startswith(("research/results/T010/logs/", "research/results/T014/")):
            path = ROOT / name
            if path.is_file():
                old_untracked[name] = {"sha256": sha(path), "bytes": path.stat().st_size}
    result = dict(schema="T026_prior_assets_v1", source_head=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        tracked_files=files, original_untracked_files=old_untracked,
        shared_overviews_excluded=sorted(SHARED))
    OUT.mkdir(parents=True, exist_ok=True)
    with SNAPSHOT.open("x") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return dict(captured=len(files), original_untracked=len(old_untracked), snapshot_sha256=sha(SNAPSHOT))


def verify():
    record = json.loads(SNAPSHOT.read_text())
    errors = []
    for name, expected in {**record["tracked_files"], **record["original_untracked_files"]}.items():
        path = ROOT / name
        if not path.is_file() or path.stat().st_size != expected["bytes"] or sha(path) != expected["sha256"]:
            errors.append(name)
    result = dict(passed=not errors, protected_tracked=len(record["tracked_files"]),
                  protected_untracked=len(record["original_untracked_files"]), changed=errors)
    if errors:
        raise RuntimeError(json.dumps(result, ensure_ascii=False))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    print(json.dumps(verify() if args.verify else capture(), ensure_ascii=False))
