"""Losslessly archive/restore completed T015 trajectories without model calls.

Pack: python3 scripts/t015_archive_results.py --results-dir research/results/T015
Restore in a fresh checkout: append --restore. Original JSONL files are never
deleted, rewritten, or overwritten. The default archive is trajectory_archives/.
The checkout's original cohort manifest.json must already exist for restoration.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tempfile


ROOT = Path(__file__).resolve().parents[1]
SOURCES = tuple(f"{policy}_traces.jsonl" for policy in ("fixed", "operator", "generic", "claims"))
SHARD_ROWS = 100
MAX_FILE_BYTES = 50_000_000  # Every committed artifact must be strictly smaller.


def digest(path: Path) -> tuple[str, int]:
    checksum, size = hashlib.sha256(), 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            checksum.update(chunk)
            size += len(chunk)
    return checksum.hexdigest(), size


def process_start(pid: str) -> str:
    # /proc stat field 22; process names can contain spaces and parentheses.
    return (Path("/proc") / pid / "stat").read_text().rsplit(")", 1)[1].split()[19]


def live_writers(directory: Path) -> list[int]:
    """Inspect actual process identity/argv/cwd, rather than stale state files."""
    writers = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            started = process_start(entry.name)
            argv = [part.decode() for part in (entry / "cmdline").read_bytes().split(b"\0") if part]
            if not any(Path(part).name == "run_t015.py" for part in argv):
                continue
            cwd = (entry / "cwd").resolve(strict=True)
            value = None
            for index, part in enumerate(argv):
                if part == "--results-dir":
                    if index + 1 == len(argv):
                        raise RuntimeError(f"Cannot resolve writer results directory for PID {entry.name}")
                    value = argv[index + 1]
                elif part.startswith("--results-dir="):
                    value = part.split("=", 1)[1]
            target = Path(value) if value is not None else ROOT / "research/results/T015"
            if not target.is_absolute():
                target = cwd / target
            if target.resolve() == directory and process_start(entry.name) == started:
                writers.append(int(entry.name))
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError as error:
            # Do not claim writer absence if an existing process cannot be inspected.
            raise RuntimeError(f"Cannot inspect /proc/{entry.name} for a live writer") from error
    return sorted(writers)


def require_idle(directory: Path) -> None:
    writers = live_writers(directory)
    if writers:
        raise ValueError(f"Refusing to touch {directory}: live run_t015 writer PID(s) {writers}")


def state(path: Path) -> tuple:
    value = path.stat()
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns


def record(line: bytes, label: str) -> str:
    try:
        row = json.loads(line)
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError(f"Incomplete or invalid JSONL row in {label}") from error
    if not isinstance(row, dict) or not isinstance(row.get("sample_id"), str) or not row["sample_id"]:
        raise ValueError(f"Missing string sample_id in {label}")
    return row["sample_id"]


def expected_cohort(directory: Path) -> tuple[list[str], str]:
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text())
    ids = manifest.get("selected_sample_ids", manifest.get("sample_ids"))
    if not isinstance(ids, list) or not ids or any(not isinstance(sid, str) or not sid for sid in ids):
        raise ValueError("Complete source manifest with selected_sample_ids is required")
    if len(set(ids)) != len(ids) or manifest.get("n_samples", len(ids)) != len(ids):
        raise ValueError("Source manifest has duplicate IDs or inconsistent cohort count")
    return sorted(ids), digest(path)[0]


def write_shard(path: Path, lines: list[bytes]) -> dict:
    raw = b"".join(lines)
    with path.open("xb") as handle:
        # Empty embedded filename and zero timestamp make headers deterministic.
        with gzip.GzipFile(filename="", mode="wb", fileobj=handle, compresslevel=9, mtime=0) as compressed:
            compressed.write(raw)
    sha, size = digest(path)
    if size >= MAX_FILE_BYTES:
        raise ValueError(f"100-row shard exceeds the <50 MB limit: {path.name} ({size} bytes)")
    return {"file": path.name, "sha256": sha, "bytes": size, "rows": len(lines),
            "raw_sha256": hashlib.sha256(raw).hexdigest(), "raw_bytes": len(raw)}


def manifest_data(archive: Path) -> dict:
    manifest_path = archive / "manifest.json"
    if manifest_path.stat().st_size >= MAX_FILE_BYTES:
        raise ValueError("Archive manifest exceeds the <50 MB limit")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != 1 or manifest.get("rows_per_shard") != SHARD_ROWS:
        raise ValueError("Unsupported archive manifest version or shard size")
    if set(manifest.get("sources", {})) != set(SOURCES):
        raise ValueError("Archive must contain all four expected trajectory sources")
    ids = manifest.get("cohort", {}).get("sample_ids")
    if (not isinstance(ids, list) or not ids
            or any(not isinstance(sid, str) or not sid for sid in ids)
            or len(set(ids)) != len(ids)
            or manifest["cohort"].get("rows") != len(ids)):
        raise ValueError("Invalid archived cohort identities")
    return manifest


def verify_archives(archive: Path, destination: Path | None = None) -> dict:
    """Verify compressed shards, uncompressed shards and complete original files.

    Optional destination is a staging directory, never the user's live sources.
    """
    manifest = manifest_data(archive)
    expected_ids = set(manifest["cohort"]["sample_ids"])
    for name, source in manifest["sources"].items():
        shards = source.get("shards")
        if not isinstance(shards, list) or not shards:
            raise ValueError(f"No shards recorded for {name}")
        combined_hash, combined_bytes, combined_rows = hashlib.sha256(), 0, 0
        ids = set()
        output = (destination / name).open("xb") if destination is not None else None
        try:
            for index, shard in enumerate(shards):
                expected_name = f"{Path(name).stem}.part-{index:05d}.jsonl.gz"
                if shard.get("file") != expected_name:
                    raise ValueError(f"Unsafe or nonsequential shard path for {name}")
                path = archive / expected_name
                sha, size = digest(path)
                if sha != shard["sha256"] or size != shard["bytes"] or size >= MAX_FILE_BYTES:
                    raise ValueError(f"Compressed shard hash/size mismatch: {path.name}")
                raw_hash, raw_bytes, raw_rows = hashlib.sha256(), 0, 0
                with gzip.open(path, "rb") as handle:
                    for line in handle:
                        sid = record(line, path.name)
                        if sid in ids:
                            raise ValueError(f"Duplicate sample_id {sid!r} in {name}")
                        ids.add(sid)
                        raw_hash.update(line)
                        combined_hash.update(line)
                        raw_bytes += len(line)
                        combined_bytes += len(line)
                        raw_rows += 1
                        combined_rows += 1
                        if output is not None:
                            output.write(line)
                if not 1 <= raw_rows <= SHARD_ROWS or (index < len(shards) - 1 and raw_rows != SHARD_ROWS):
                    raise ValueError(f"Invalid JSONL shard row count: {path.name}")
                if (raw_hash.hexdigest(), raw_bytes, raw_rows) != (shard["raw_sha256"], shard["raw_bytes"], shard["rows"]):
                    raise ValueError(f"Uncompressed shard hash/bytes/rows mismatch: {path.name}")
            if (combined_hash.hexdigest(), combined_bytes, combined_rows) != (source["raw_sha256"], source["raw_bytes"], source["rows"]):
                raise ValueError(f"Combined original hash/bytes/rows mismatch: {name}")
            if ids != expected_ids:
                raise ValueError(f"Incomplete/different cohort in archived source: {name}")
        finally:
            if output is not None:
                output.close()
    return manifest


def check_original(path: Path, source: dict) -> None:
    if digest(path) != (source["raw_sha256"], source["raw_bytes"]):
        raise ValueError(f"Refusing to overwrite a different existing original: {path}")
    with path.open("rb") as handle:
        count = sum(1 for line in handle if record(line, str(path)))
    if count != source["rows"]:
        raise ValueError(f"Existing original row count differs: {path}")


def pack(directory: Path, archive: Path) -> dict:
    require_idle(directory)
    ids, cohort_sha = expected_cohort(directory)
    initial = {name: state(directory / name) for name in SOURCES}
    if archive.exists() and any(archive.iterdir()):
        existing = verify_archives(archive)
        if existing["cohort"]["sample_ids"] != ids or existing["cohort"]["source_manifest_sha256"] != cohort_sha:
            raise ValueError("Existing archive uses a different source cohort manifest")
        for name, source in existing["sources"].items():
            check_original(directory / name, source)
        require_idle(directory)
        if initial != {name: state(directory / name) for name in SOURCES}:
            raise ValueError("Source changed during archive verification")
        return {"status": "already_verified", "manifest": str(archive / "manifest.json")}

    archive.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{archive.name}.tmp-", dir=archive.parent) as temporary:
        staging = Path(temporary) / "payload"
        staging.mkdir()
        manifest = {"version": 1, "compression": "gzip level=9, mtime=0, empty filename",
                    "rows_per_shard": SHARD_ROWS, "max_artifact_bytes_exclusive": MAX_FILE_BYTES,
                    "cohort": {"rows": len(ids), "sample_ids": ids, "source_manifest_sha256": cohort_sha},
                    "sources": {}}
        for name in SOURCES:
            source_hash, source_bytes, source_rows = hashlib.sha256(), 0, 0
            seen, shards, lines = set(), [], []
            with (directory / name).open("rb") as handle:
                for line in handle:
                    sid = record(line, name)
                    if sid in seen:
                        raise ValueError(f"Duplicate source sample_id {sid!r} in {name}")
                    seen.add(sid)
                    source_hash.update(line)
                    source_bytes += len(line)
                    source_rows += 1
                    lines.append(line)
                    if len(lines) == SHARD_ROWS:
                        shard = staging / f"{Path(name).stem}.part-{len(shards):05d}.jsonl.gz"
                        shards.append(write_shard(shard, lines))
                        lines = []
            if lines:
                shard = staging / f"{Path(name).stem}.part-{len(shards):05d}.jsonl.gz"
                shards.append(write_shard(shard, lines))
            if seen != set(ids):
                raise ValueError(f"Refusing to archive unfinished/different cohort in {name}: {len(seen)}/{len(ids)} rows")
            manifest["sources"][name] = {"raw_sha256": source_hash.hexdigest(), "raw_bytes": source_bytes,
                                          "rows": source_rows, "shards": shards}
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        verify_archives(staging)
        require_idle(directory)
        if initial != {name: state(directory / name) for name in SOURCES} or digest(directory / "manifest.json")[0] != cohort_sha:
            raise ValueError("Source files or cohort manifest changed during packing; nothing published")
        if archive.exists():
            archive.rmdir()  # Empty only; refuse to replace another process's published archive.
        os.rename(staging, archive)
    return {"status": "archived", "manifest": str(archive / "manifest.json"), "source_rows_each": len(ids)}


def require_matching_cohort(directory: Path, manifest: dict) -> None:
    """Never restore trajectories into a missing or different source cohort."""
    if not (directory / "manifest.json").is_file():
        raise ValueError(f"Restore requires the original cohort manifest.json in {directory}")
    ids, source_sha = expected_cohort(directory)
    cohort = manifest["cohort"]
    if (source_sha != cohort["source_manifest_sha256"]
            or ids != sorted(cohort["sample_ids"])
            or len(ids) != cohort["rows"]):
        raise ValueError("Refusing restore: target cohort manifest hash, sample IDs, or count differs from the archive")


def restore(directory: Path, archive: Path) -> dict:
    require_idle(directory)
    require_matching_cohort(directory, manifest_data(archive))
    with tempfile.TemporaryDirectory(prefix=".trajectory_restore-", dir=directory) as temporary:
        staging = Path(temporary)
        # Verify every shard and source before creating any original file.
        manifest = verify_archives(archive, staging)
        require_matching_cohort(directory, manifest)
        for name, source in manifest["sources"].items():
            path = directory / name
            if path.exists():
                check_original(path, source)
        require_idle(directory)
        require_matching_cohort(directory, manifest)
        restored, skipped = [], []
        for name, source in manifest["sources"].items():
            path = directory / name
            if path.exists():
                check_original(path, source)
                skipped.append(name)
            else:
                # Atomic exclusive creation: never replace an existing file, even
                # if another process creates one after the preceding validation.
                os.link(staging / name, path)
                restored.append(name)
    return {"status": "restored", "restored": restored, "identical_originals_skipped": skipped}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "research/results/T015")
    parser.add_argument("--archive-dir", type=Path, help="Default: RESULTS_DIR/trajectory_archives")
    parser.add_argument("--restore", action="store_true", help="Restore only with the identical existing cohort manifest; refuse differing files")
    args = parser.parse_args()
    directory = args.results_dir.resolve()
    archive = (args.archive_dir or directory / "trajectory_archives").resolve()
    if archive == directory:
        parser.error("--archive-dir must be separate from --results-dir")
    try:
        result = restore(directory, archive) if args.restore else pack(directory, archive)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, EOFError) as error:
        parser.exit(2, f"Trajectory archive refused: {error}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
