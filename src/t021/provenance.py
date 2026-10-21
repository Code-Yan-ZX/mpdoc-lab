"""Deterministic, CPU-only fingerprints for the implementations used by T021.

Hash small executable/configuration assets in full. Large embedding tensors and
weight shards receive explicitly labelled stat inventories; historical checksum
manifests are evidence of prior verification, not a claim of a new weight hash.
No repository remotes, credentials, generated answers, grades or logs are read.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
ART = Path("/home/yzx/doct/artifacts")
SOURCE_DIRS = ("agent", "modules", "pipeline", "utils", "prompts")
PACKAGES = ("openai", "httpx", "httpx2", "autogen", "pyautogen", "ag2", "torch",
            "transformers", "tokenizers", "colpali-engine", "peft", "vllm",
            "numpy", "PyMuPDF", "Pillow")


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _hash_files(root, paths):
    root = Path(root)
    records = {}
    for path in sorted(set(Path(path) for path in paths)):
        if not path.is_file():
            raise FileNotFoundError(f"Missing provenance input: {path}")
        records[str(path.relative_to(root))] = {"sha256": _sha(path),
                                               "bytes": path.stat().st_size}
    return {"root": str(root), "resolved_root": str(root.resolve()),
            "verification": "sha256_full_file", "file_count": len(records),
            "total_bytes": sum(row["bytes"] for row in records.values()),
            "files": records, "inventory_sha256": _digest(records)}


def _stat_inventory(root, paths):
    root = Path(root)
    records = {}
    for path in sorted(set(Path(path) for path in paths)):
        stat = path.stat()
        record = {"bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        if path.is_symlink():
            record["symlink_target"] = os.readlink(path)
        records[str(path.relative_to(root))] = record
    return {"root": str(root), "resolved_root": str(root.resolve()),
            "verification": "stat_inventory_only_no_content_hash",
            "file_count": len(records),
            "total_bytes_of_references": sum(row["bytes"] for row in records.values()),
            "files": records, "stat_inventory_sha256": _digest(records),
            "limitation": "Inventory hash fingerprints metadata, not tensor/weight bytes; equal stats do not prove equal contents."}


def _git(root, pathspec):
    """Read commit and source-only dirty paths, never git remote configuration."""
    root = Path(root)
    try:
        commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"],
                                         stderr=subprocess.DEVNULL, text=True, timeout=10).strip()
        status = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain=v1", "-z",
             "--untracked-files=all", "--", *pathspec],
            stderr=subprocess.DEVNULL, timeout=10)
    except (OSError, subprocess.SubprocessError):
        marker = root / "OFFICIAL_COMMIT.txt"
        return {"git_available": False,
                "official_commit_marker": ({"path": str(marker), "sha256": _sha(marker),
                                             "value": marker.read_text().strip()}
                                            if marker.is_file() else None),
                "limitation": "No accessible git checkout; source-file hashes remain authoritative."}
    parts = status.decode("utf-8", errors="replace").split("\0")
    dirty, index = [], 0
    while index < len(parts):
        item = parts[index]
        index += 1
        if not item:
            continue
        code, path = item[:2], item[3:]
        row = {"status": code, "path": path}
        if "R" in code or "C" in code:
            row["original_path"] = parts[index]
            index += 1
        dirty.append(row)
    return {"git_available": True, "commit": commit,
            "dirty_scope": list(pathspec), "dirty_paths": dirty,
            "generated_results_excluded": True}


def _source(root, directories, extra=()):
    root = Path(root)
    files = [path for directory in directories for path in (root / directory).rglob("*")
             if path.is_file() and "__pycache__" not in path.parts
             and path.suffix in (".py", ".txt", ".jinja", ".jinja2", ".yaml", ".yml", ".json")]
    files.extend(root / relative for relative in extra if (root / relative).is_file())
    if not files:
        raise ValueError(f"No implementation source files found in {root}")
    return _hash_files(root, files)


def _model(root):
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(root)
    controls = [path for path in root.iterdir() if path.is_file()
                and path.suffix in (".json", ".jinja", ".jinja2", ".txt", ".py", ".model")]
    configs = {}
    templates = {}
    for name in ("config.json", "tokenizer_config.json", "preprocessor_config.json",
                 "processor_config.json", "adapter_config.json", "generation_config.json"):
        path = root / name
        if not path.is_file():
            continue
        value = json.loads(path.read_text())
        configs[name] = {key: value[key] for key in (
            "model_type", "architectures", "transformers_version", "torch_dtype", "dtype",
            "tokenizer_class", "processor_class", "image_processor_type", "peft_type",
            "revision", "base_model_name_or_path") if key in value}
        template = value.get("chat_template")
        if template is not None:
            templates[name + ":chat_template"] = {"sha256": _digest(template),
                                                   "hash_encoding": "canonical_json_utf8"}
    for path in controls:
        if path.suffix in (".jinja", ".jinja2") or "chat_template" in path.name:
            templates[path.name] = {"sha256": _sha(path), "hash_encoding": "file_bytes"}
    weights = [path for path in root.iterdir() if path.is_file()
               and path.suffix in (".safetensors", ".bin", ".pt", ".pth")]
    return {"control_files": _hash_files(root, controls),
            "declared_versions_and_classes": configs, "chat_templates": templates,
            "weights": _stat_inventory(root, weights)}


def _environment(name):
    executable = ART / "envs" / name / "bin/python"
    # Package metadata only: this deliberately imports no torch/transformers/
    # vLLM/model packages and cannot initialize CUDA or contact a model service.
    code = ("import importlib.metadata as m,json,sys\n"
            f"names={PACKAGES!r}\n"
            "versions={}\n"
            "for name in names:\n"
            " try: versions[name]=m.version(name)\n"
            " except m.PackageNotFoundError: versions[name]=None\n"
            "print(json.dumps({'python':sys.version.split()[0],'packages':versions}))\n")
    result = subprocess.run([str(executable), "-c", code], capture_output=True,
                            text=True, check=True, timeout=30)
    metadata = json.loads(result.stdout)
    return {"executable": str(executable), **metadata}


def manifest():
    """Return a stable manifest; do not mutate files or make any model calls."""
    shared = ART / "mmlb/qwen35_9b/summaries"
    sd_summaries = ART / "SimpleDoc/outputs/qwen35_9b/summaries"
    memory = shared / "doc_memory"
    embedding_dir = ROOT / "data/MMLongBench/embeddings"
    if not all(path.is_dir() for path in (shared, sd_summaries, memory, embedding_dir)):
        raise FileNotFoundError("Missing required baseline static preprocessing directory")
    top30 = ROOT / "data/MMLongBench/query_top_pages/top_pages_k30_full.json"
    previous = [path for path in (ART / "files_qwen35_9b.sha256", ART / "files_colqwen_base.sha256")
                if path.is_file()]
    with ThreadPoolExecutor(max_workers=3) as pool:
        environments = dict(zip(("mpdoc", "docmemo", "doclens"),
                                pool.map(_environment, ("mpdoc", "docmemo", "doclens"))))
    return {
        "version": "T021_actual_source_and_static_assets_v1",
        "sources": {
            "sd": _source(ART / "SimpleDoc", SOURCE_DIRS, ("requirements.txt",)),
            "sdp": _source(ROOT, SOURCE_DIRS, ("requirements.txt",)),
            "docmemo": _source(ART / "DocMemo", SOURCE_DIRS, ("requirements.txt",)),
            "doclens": _source(ART / "DocLens", ("agents", "utils", "prompts"),
                               ("main.py", "requirements.txt", "OFFICIAL_COMMIT.txt")),
        },
        "models": {
            "Qwen3.5-9B": _model(ART / "models/Qwen3.5-9B"),
            "colqwen2.5-v0.2_adapter": _model(ART / "models/colqwen2.5-v0.2"),
            "colqwen2.5_base": _model(ART / "models/colqwen2.5-base"),
        },
        "static_assets": {
            "sd_summaries": _hash_files(sd_summaries, sd_summaries.glob("*.json")),
            "sdp_docmemo_page_summaries": _hash_files(shared, shared.glob("*.json")),
            "docmemo_document_memory": _hash_files(memory, memory.glob("*.json")),
            "sdp_cached_original_query_top30": _hash_files(top30.parent, [top30]),
            "page_embeddings": _stat_inventory(embedding_dir, embedding_dir.glob("*.pt")),
            "historical_download_verification_manifests": {
                **_hash_files(ART, previous),
                "evidence_scope": "Existing files only; no new verification of weight or embedding contents was performed by this manifest.",
                "prior_report": str(ROOT / "research/reports/T001_report.md"),
                "prior_report_sha256": _sha(ROOT / "research/reports/T001_report.md"),
            },
        },
        "environments": environments,
        "git_state": {
            "sd": _git(ART / "SimpleDoc", [*SOURCE_DIRS, "requirements.txt"]),
            "sdp": _git(ROOT, [*SOURCE_DIRS, "requirements.txt"]),
            "docmemo": _git(ART / "DocMemo", [*SOURCE_DIRS, "requirements.txt"]),
            "doclens": _git(ART / "DocLens", ["agents", "utils", "prompts", "main.py",
                                                   "requirements.txt", "OFFICIAL_COMMIT.txt"]),
        },
        "notes": [
            "No model/API calls or GPU imports; source/configuration/static text assets are hashed in full.",
            "Large weight shards and embedding tensors are stat inventories only; historical verification is labelled separately.",
            "Static preprocessing is retained with each method's established source: SD official summaries, SDP/DocMemo shared summaries and DocMemo memory.",
            "DocLens MinerU pages/JPEG/crop resources are observed by its per-sample adapter; this manifest does not recursively hash those large prepared document trees.",
            "Online method costs exclude previously generated summaries, document memory, embedding indexes and MinerU parsing; their paths and available provenance are retained.",
            "No git remote URLs, authorization headers or credential-file contents are collected.",
            "git_state is a separate historical snapshot; exclude it when comparing implementation/static-asset fidelity across a resume.",
        ],
    }


if __name__ == "__main__":
    print(json.dumps(manifest(), ensure_ascii=False, indent=2))
