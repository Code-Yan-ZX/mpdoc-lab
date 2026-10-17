"""Lossless deterministic T017 trace archives. Run only after writers stop.

Default archive mode writes ``trace_archive/index.json`` and gzip chunks, checks
all bytes, copies the original to ARTIFACT_ROOT, then atomically replaces the
original trace with a symlink. ``--restore`` reconstructs that artifact/link;
``--verify`` is read-only. Stage gzip chunks and index in git, not raw traces.
All default paths are derived from this file, independently of the shell cwd.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / "research/results/T017"
DEFAULT_COHORT = DEFAULT_RESULTS / "cohort.jsonl"
DEFAULT_ARTIFACT_ROOT = Path(os.environ.get("ARTIFACT_ROOT", "/home/yzx/doct/artifacts"))
MAX_LINES = 40
MAX_COMPRESSED_BYTES = 50_000_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _path_record(path: Path) -> dict[str, str]:
    absolute = path.absolute()
    try:
        return {"base": "repository", "path": absolute.relative_to(ROOT).as_posix()}
    except ValueError:
        return {"base": "absolute", "path": absolute.as_posix()}


def _recorded_path(record: dict[str, str]) -> Path:
    if record["base"] == "repository":
        return ROOT / record["path"]
    if record["base"] == "absolute":
        return Path(record["path"])
    raise ValueError("Unknown manifest path base")


def _gzip(data: bytes) -> bytes:
    destination = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=destination, compresslevel=9, mtime=0) as handle:
        handle.write(data)
    return destination.getvalue()


def _keys(lines: list[bytes]) -> list[dict[str, str]]:
    keys = []
    for line in lines:
        row = json.loads(line)
        if (not isinstance(row, dict) or not isinstance(row.get("sample_id"), str)
                or not isinstance(row.get("policy"), str)):
            raise ValueError("Each trace line must have string sample_id and policy")
        keys.append({"sample_id": row["sample_id"], "policy": row["policy"]})
    return keys


def _cohort_record(path: Path) -> dict[str, Any]:
    return {**_path_record(path), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def _source_record(path: Path) -> dict[str, Any]:
    digest, size, lines = hashlib.sha256(), 0, 0
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            size += len(line)
            lines += 1
    return {**_path_record(path), "filename": "traces.jsonl", "sha256": digest.hexdigest(),
            "bytes": size, "lines": lines}


def _safe_chunk_path(archive_dir: Path, filename: str) -> Path:
    if not isinstance(filename, str) or Path(filename).name != filename or filename in {"", ".", ".."}:
        raise ValueError("Unsafe archive chunk path")
    return archive_dir / filename


def verify_archive(archive_dir: Path, *, cohort_path: Path | None = None) -> dict[str, Any]:
    """Verify manifest, compressed bytes, restored bytes and every identity; write nothing."""
    archive_dir = Path(archive_dir).absolute()
    index_path = archive_dir / "index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if index.get("format") != "t017-traces-gzip-v1":
        raise ValueError("Unsupported archive format")
    if index["compression"] != {"codec": "gzip", "level": 9, "mtime": 0, "filename": ""}:
        raise ValueError("Unexpected deterministic compression settings")
    cohort = cohort_path or _recorded_path(index["cohort"])
    if sha256_file(cohort) != index["cohort"]["sha256"] or cohort.stat().st_size != index["cohort"]["bytes"]:
        raise ValueError("Full cohort does not match archive binding")
    source_digest, total_bytes, total_lines = hashlib.sha256(), 0, 0
    filenames = []
    for number, chunk in enumerate(index["chunks"]):
        filename = f"part-{number:04d}.jsonl.gz"
        if chunk["filename"] != filename:
            raise ValueError("Chunks must have contiguous deterministic names/order")
        filenames.append(filename)
        path = _safe_chunk_path(archive_dir, filename)
        compressed = path.read_bytes()
        if len(compressed) != chunk["compressed_bytes"] or _sha(compressed) != chunk["compressed_sha256"]:
            raise ValueError(f"Compressed chunk mismatch: {filename}")
        if len(compressed) >= MAX_COMPRESSED_BYTES:
            raise ValueError(f"Compressed chunk violates git file size bound: {filename}")
        # mtime and optional-header flags verify the deterministic gzip header;
        # decompress also checks its CRC and uncompressed-size trailer.
        if compressed[:4] != b"\x1f\x8b\x08\x00" or compressed[4:8] != b"\x00\x00\x00\x00":
            raise ValueError(f"Nondeterministic gzip header: {filename}")
        restored = gzip.decompress(compressed)
        if len(restored) != chunk["raw_bytes"] or _sha(restored) != chunk["raw_sha256"]:
            raise ValueError(f"Restored chunk mismatch: {filename}")
        lines = restored.splitlines(keepends=True)
        if len(lines) != chunk["lines"] or not 0 < len(lines) <= MAX_LINES:
            raise ValueError(f"Chunk line-count violation: {filename}")
        if _keys(lines) != chunk["sample_keys"]:
            raise ValueError(f"Trace identity mismatch: {filename}")
        source_digest.update(restored)
        total_bytes += len(restored)
        total_lines += len(lines)
    if sorted(path.name for path in archive_dir.glob("*.jsonl.gz")) != filenames:
        raise ValueError("Unexpected or missing archive chunks")
    source = index["source"]
    if (source_digest.hexdigest() != source["sha256"] or total_bytes != source["bytes"]
            or total_lines != source["lines"]):
        raise ValueError("Joined chunk bytes do not match original trace")
    if index["limits"] != {"max_lines": MAX_LINES, "max_compressed_bytes_exclusive": MAX_COMPRESSED_BYTES}:
        raise ValueError("Archive limits do not match this format")
    return index


def _original_path(index: dict[str, Any], artifact_root: Path) -> Path:
    relative = Path(index["artifact_original_relative_path"])
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Unsafe artifact original path")
    return artifact_root.absolute() / relative


def _check_existing(path: Path, source: dict[str, Any]) -> None:
    if path.stat().st_size != source["bytes"] or sha256_file(path) != source["sha256"]:
        raise FileExistsError(f"Refusing to overwrite mismatching existing file: {path}")


def _publish_original(temporary: Path, original: Path, source: dict[str, Any]) -> None:
    _check_existing(temporary, source)
    if original.exists() or original.is_symlink():
        _check_existing(original, source)
        temporary.unlink()
    else:
        # Hard-link publication is atomic and cannot overwrite a concurrent
        # existing file. The temporary and destination share one filesystem.
        try:
            os.link(temporary, original)
        except FileExistsError:
            _check_existing(original, source)
        temporary.unlink()
    _check_existing(original, source)


def _link_trace(directory: Path, original: Path, source: dict[str, Any]) -> None:
    target = directory / "traces.jsonl"
    if target.exists() or target.is_symlink():
        # Include symlink targets: a stale/dangling or mismatching link must
        # never be silently replaced during restoration.
        _check_existing(target, source)
        if target.is_symlink() and target.resolve() == original.resolve():
            return
    directory.mkdir(parents=True, exist_ok=True)
    temporary = directory / f".traces.jsonl.link-{os.getpid()}"
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"Stale temporary symlink: {temporary}")
    try:
        temporary.symlink_to(original)
        os.replace(temporary, target)
    finally:
        if temporary.is_symlink():
            temporary.unlink()


def archive(directory: Path, *, artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
            cohort_path: Path = DEFAULT_COHORT) -> dict[str, Any]:
    """Archive one stable raw trace, then verify/copy/link its original bytes."""
    directory, cohort_path = Path(directory).absolute(), Path(cohort_path).absolute()
    source_path = directory / "traces.jsonl"
    source = _source_record(source_path)
    archive_dir = directory / "trace_archive"
    if archive_dir.exists():
        index = verify_archive(archive_dir, cohort_path=cohort_path)
        if index["source"] != source:
            raise FileExistsError("Existing archive is bound to a different original trace")
    else:
        staging = Path(tempfile.mkdtemp(prefix=".trace_archive-", dir=directory))
        try:
            chunks = []

            def write_chunk(lines: list[bytes]) -> None:
                raw = b"".join(lines)
                compressed = _gzip(raw)
                if len(compressed) >= MAX_COMPRESSED_BYTES:
                    if len(lines) == 1:
                        raise ValueError("A single compressed trace line exceeds the git size bound")
                    middle = len(lines) // 2
                    write_chunk(lines[:middle])
                    write_chunk(lines[middle:])
                    return
                filename = f"part-{len(chunks):04d}.jsonl.gz"
                (staging / filename).write_bytes(compressed)
                chunks.append({"filename": filename, "compressed_sha256": _sha(compressed),
                    "compressed_bytes": len(compressed), "raw_sha256": _sha(raw), "raw_bytes": len(raw),
                    "lines": len(lines), "sample_keys": _keys(lines)})

            with source_path.open("rb") as handle:
                pending = []
                for line in handle:
                    pending.append(line)
                    if len(pending) == MAX_LINES:
                        write_chunk(pending)
                        pending = []
                if pending:
                    write_chunk(pending)
            try:
                context = directory.relative_to(DEFAULT_RESULTS).as_posix()
            except ValueError:
                context = "external-" + hashlib.sha256(str(directory).encode()).hexdigest()[:16]
            index = {"format": "t017-traces-gzip-v1", "source": source, "cohort": _cohort_record(cohort_path),
                "compression": {"codec": "gzip", "level": 9, "mtime": 0, "filename": ""},
                "limits": {"max_lines": MAX_LINES, "max_compressed_bytes_exclusive": MAX_COMPRESSED_BYTES},
                "artifact_original_relative_path": f"t017/archive_originals/{context}/traces.{source['sha256']}.jsonl",
                "chunks": chunks}
            (staging / "index.json").write_text(json.dumps(index, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            verify_archive(staging, cohort_path=cohort_path)
            _check_existing(source_path, source)
            if archive_dir.exists():
                raise FileExistsError("Archive directory appeared concurrently")
            staging.rename(archive_dir)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    original = _original_path(index, Path(artifact_root))
    original.parent.mkdir(parents=True, exist_ok=True)
    if original.exists() or original.is_symlink():
        _check_existing(original, source)
    else:
        descriptor, name = tempfile.mkstemp(prefix=".copy-", suffix=".jsonl", dir=original.parent)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as dest, source_path.open("rb") as src:
                shutil.copyfileobj(src, dest, length=1024 * 1024)
                dest.flush()
                os.fsync(dest.fileno())
            _publish_original(temporary, original, source)
        finally:
            if temporary.exists():
                temporary.unlink()
    # Detect changes during archiving/copying before replacing the raw path.
    _check_existing(source_path, source)
    _link_trace(directory, original, source)
    return index


def restore(directory: Path, *, artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
            cohort_path: Path | None = None) -> dict[str, Any]:
    """Restore exact source bytes to artifacts and create the normal trace path."""
    directory = Path(directory).absolute()
    archive_dir = directory / "trace_archive"
    index = verify_archive(archive_dir, cohort_path=cohort_path)
    source, target = index["source"], directory / "traces.jsonl"
    original = _original_path(index, Path(artifact_root))
    if target.exists() or target.is_symlink():
        if target.is_symlink() and not target.exists():
            # Restoring a missing artifact is the normal recovery path for a
            # dangling link left by this archiver. An unrelated link is kept.
            if target.resolve(strict=False) != original.resolve(strict=False):
                raise FileExistsError(f"Refusing to replace unrelated dangling symlink: {target}")
        else:
            _check_existing(target, source)
    original.parent.mkdir(parents=True, exist_ok=True)
    if original.exists() or original.is_symlink():
        _check_existing(original, source)
    else:
        descriptor, name = tempfile.mkstemp(prefix=".restore-", suffix=".jsonl", dir=original.parent)
        temporary = Path(name)
        try:
            with os.fdopen(descriptor, "wb") as handle:
                for chunk in index["chunks"]:
                    with gzip.open(_safe_chunk_path(archive_dir, chunk["filename"]), "rb") as data:
                        shutil.copyfileobj(data, handle, length=1024 * 1024)
                handle.flush()
                os.fsync(handle.fileno())
            _publish_original(temporary, original, source)
        finally:
            if temporary.exists():
                temporary.unlink()
    _link_trace(directory, original, source)
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, action="append", help="Repeat for multiple trace directories")
    parser.add_argument("--artifact-root", type=Path, default=DEFAULT_ARTIFACT_ROOT)
    parser.add_argument("--cohort", type=Path, default=DEFAULT_COHORT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--restore", action="store_true")
    mode.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    directories = args.directory or [DEFAULT_RESULTS / name for name in ("smoke_v1", "smoke_v2", "smoke_v3", "smoke", "boundary_v2", "boundary_v3", "boundary", "study_generated", "study")]
    for directory in directories:
        if args.verify:
            index = verify_archive(directory / "trace_archive", cohort_path=args.cohort)
        elif args.restore:
            index = restore(directory, artifact_root=args.artifact_root, cohort_path=args.cohort)
        else:
            index = archive(directory, artifact_root=args.artifact_root, cohort_path=args.cohort)
        print(json.dumps({"directory": str(directory.absolute()), "mode": "verify" if args.verify else "restore" if args.restore else "archive",
            "source_sha256": index["source"]["sha256"], "source_bytes": index["source"]["bytes"],
            "source_lines": index["source"]["lines"], "chunks": len(index["chunks"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
