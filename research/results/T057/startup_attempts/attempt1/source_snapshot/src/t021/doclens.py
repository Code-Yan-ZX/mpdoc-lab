"""Fresh T021 DocLens runs using the installed, patched official implementation.

Run this adapter in the DocLens environment, in a separate process from the other
methods (upstream imports packages named ``agents``, ``prompts`` and ``utils``)::

    /home/yzx/doct/artifacts/envs/doclens/bin/python -m src.t021.doclens \
        --samples cohort.json --output-dir results/doclens

The official navigator, element-localizer input builder, eight answer samples,
and adjudicator are retained. The shared transport enforces the model and output
settings and records every actual HTTP attempt. Ground truth never reaches the
official processor, whose inline evaluator is therefore never invoked.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OFFICIAL_ROOT = Path("/home/yzx/doct/artifacts/DocLens")
DEFAULT_PYTHON = Path("/home/yzx/doct/artifacts/envs/doclens/bin/python")
OFFICIAL_COMMIT = "1d7e6e6452c71b665b9029e5fef374357d9f3788"
SOURCE_FILES = (
    "agents/base_agent.py", "agents/page_navigator_agent.py",
    "agents/answer_sampler_agent.py", "agents/adjudicator_agent.py",
    "utils/generation_utils.py", "utils/doclens_processor.py",
    "utils/config.py", "prompts/agent_prompts.py",
)


class ResourceError(RuntimeError):
    """Official code or prepared document resources are unavailable."""


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _sample_input(row: dict) -> dict:
    data = row.get("input", row)
    if not isinstance(data, dict) or not data.get("doc_id") or not data.get("question"):
        raise ValueError("Each sample needs doc_id and question (or an input object containing them).")
    return data


def _sample_id(row: dict) -> str:
    if row.get("sample_id") is not None:
        return str(row["sample_id"])
    data = _sample_input(row)
    key = json.dumps([data["doc_id"], data["question"]], ensure_ascii=False)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]


def _file_key(sample_id: str) -> str:
    readable = re.sub(r"[^a-zA-Z0-9_.-]", "_", sample_id)[:72]
    return f"{readable}-{hashlib.sha256(sample_id.encode()).hexdigest()[:10]}"


def inspect_resources(sample: dict, official_root: Path = DEFAULT_OFFICIAL_ROOT) -> dict:
    """Inspect exactly the JPEG/Markdown/crop resources the official code reads."""
    data = _sample_input(sample)
    doc_id = str(data["doc_id"])
    if Path(doc_id).name != doc_id:
        raise ValueError(f"Expected a document filename, got {doc_id!r}")
    official_root = Path(official_root).resolve()
    directory = official_root / "data/MMLongBenchDoc/documents" / Path(doc_id).stem
    images = sorted((p for p in directory.glob("*.jpeg") if p.stem.isdigit()),
                    key=lambda p: int(p.stem))
    pages = [int(p.stem) for p in images]
    missing = []
    if not pages:
        missing.append(str(directory / "*.jpeg"))
    elif pages != list(range(1, max(pages) + 1)):
        missing.extend(str(directory / f"{p}.jpeg")
                       for p in sorted(set(range(1, max(pages) + 1)) - set(pages)))
    page_resources = []
    for image in images:
        page = int(image.stem)
        markdown = directory / f"MinerU_Page{page}" / f"{page}.md"
        if not markdown.is_file():
            missing.append(str(markdown))
        crops = sorted((directory / f"MinerU_Page{page}/images").glob("*.jpg"))
        page_resources.append({"page": page, "image_path": str(image),
                               "markdown_path": str(markdown),
                               "crop_paths": [str(p) for p in crops]})
    return {"doc_id": doc_id, "directory": str(directory), "pages": pages,
            "page_resources": page_resources, "missing_resources": missing,
            "ready": not missing}


def _source_manifest(official_root: Path) -> dict:
    marker = official_root / "OFFICIAL_COMMIT.txt"
    if not marker.is_file():
        raise ResourceError(f"Missing official checkout marker: {marker}")
    commit = marker.read_text(encoding="utf-8").strip()
    if commit != OFFICIAL_COMMIT:
        raise ResourceError(f"Expected official DocLens {OFFICIAL_COMMIT}; marker reports {commit!r}")
    hashes = {}
    for relative in SOURCE_FILES:
        path = official_root / relative
        if not path.is_file():
            raise ResourceError(f"Missing official source: {path}")
        hashes[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"official_root": str(official_root), "official_commit": commit,
            "source_sha256": hashes,
            "implementation": "official_with_existing_T009_patches",
            "phase1_candidate_num": 8, "phase2_candidate_num": 8,
            "phase1_input_mode": "use_ocr", "phase2_input_mode": "use_element_localizer"}


def _pages_in_content(content: list[dict]) -> list[int]:
    pages = []
    for part in content:
        if part.get("type") == "text":
            match = re.search(r"Screenshot of page\s+(\d+)", part.get("text", ""))
            if match:
                pages.append(int(match.group(1)))
    return pages


class _OfficialRuntime:
    """One isolated worker loads official modules once for its whole cohort."""

    def __init__(self, official_root: Path, endpoint: str, output_dir: Path):
        self.official_root = official_root.resolve()
        self.manifest = _source_manifest(self.official_root)
        self.stage_calls: list[dict] = []
        self.content_reads: list[dict] = []
        self.resources: dict = {}
        os.environ["QWEN_BASE_URL"] = endpoint.rstrip("/")
        os.environ["QWEN_API_KEY"] = "EMPTY"
        os.environ["QWEN_MODEL_NAME"] = "docmemo-model"
        for name in ("agents", "prompts", "utils"):
            if name in sys.modules:
                module_file = str(getattr(sys.modules[name], "__file__", ""))
                if not module_file.startswith(str(self.official_root) + os.sep):
                    raise RuntimeError(f"Package {name!r} already loaded from {module_file}; use a separate DocLens worker.")
        sys.path.insert(0, str(self.official_root))
        generation = importlib.import_module("utils.generation_utils")
        config = importlib.import_module("utils.config")
        processor = importlib.import_module("utils.doclens_processor")
        prompts = importlib.import_module("prompts.agent_prompts")
        navigator = importlib.import_module("agents.page_navigator_agent")
        sampler = importlib.import_module("agents.answer_sampler_agent")
        adjudicator = importlib.import_module("agents.adjudicator_agent")
        base = importlib.import_module("agents.base_agent")

        # Observe original inputs and outputs without replacing any agent logic.
        original_content = generation.get_doc_content_list_async
        original_call = base.BaseAgent.call_llm_with_retry_async

        async def observed_content(*args, **kwargs):
            content = await original_content(*args, **kwargs)
            pages = _pages_in_content(content)
            mode = kwargs.get("input_mode")
            by_page = {r["page"]: r for r in self.resources.get("page_resources", [])}
            self.content_reads.append({"input_pages": kwargs.get("input_pages"),
                                       "input_mode": mode, "pages": pages,
                                       "image_count": sum(p.get("type") == "image" for p in content),
                                       "resources": [by_page[p] for p in pages if p in by_page]})
            return content

        async def observed_call(agent, *args, **kwargs):
            content = kwargs.get("content_list", args[0] if args else [])
            entry = {"stage": type(agent).__name__, "pages": _pages_in_content(content),
                     "candidate_num": kwargs.get("candidate_num"),
                     "temperature": kwargs.get("temperature"),
                     "image_count": sum(p.get("type") == "image" for p in content),
                     "text_chars": sum(len(p.get("text", "")) for p in content)}
            self.stage_calls.append(entry)
            started = time.monotonic()
            try:
                responses, consumed = await original_call(agent, *args, **kwargs)
                entry.update(responses=responses, official_consumed_tokens=consumed)
                return responses, consumed
            except Exception as exc:
                entry["error"] = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                entry["elapsed_seconds"] = time.monotonic() - started

        generation.get_doc_content_list_async = observed_content
        base.BaseAgent.call_llm_with_retry_async = observed_call
        cfg = config.ExpConfig(
            phase1_input_pages="all", phase1_input_mode="use_ocr", phase1_candidate_num=8,
            phase2_input_pages="pgnav_all_located_pages", phase2_input_mode="use_element_localizer",
            phase2_candidate_num=8, dataset_name="MMLongBenchDoc", model_name="qwen3.5-9b",
            phase_name="end2end", temperature=0.7, exp_name="t021", timestamp="t021",
            work_dir=self.official_root)
        self.processor = processor.DocLensProcessor(
            exp_config=cfg,
            page_navigator=navigator.PageNavigator(model_name=cfg.model_name,
                system_prompt=prompts.PAGE_NAVIGATOR_SYSTEM_PROMPT, exp_config=cfg),
            answer_sampler=sampler.AnswerSampler(model_name=cfg.model_name,
                system_prompt=prompts.ANSWER_SAMPLER_SYSTEM_PROMPT, exp_config=cfg),
            adjudicator=adjudicator.Adjudicator(model_name=cfg.model_name,
                system_prompt=prompts.ADJUDICATOR_SYSTEM_PROMPT, exp_config=cfg),
            vanilla_reader=None)
        _write_json(output_dir / "official_source.json", self.manifest)

    async def process(self, sample: dict) -> dict:
        self.stage_calls = []
        self.content_reads = []
        self.resources = inspect_resources(sample, self.official_root)
        if not self.resources["ready"]:
            raise ResourceError("Missing official document resources: " + "; ".join(self.resources["missing_resources"][:8]))
        data = _sample_input(sample)
        # Do not pass GT evidence pages, prior predictions, or the answer to agents.
        model_input = {"doc_id": str(data["doc_id"]), "question": str(data["question"])}
        return await self.processor.process_single_document(model_input)


def _base_result(row: dict) -> dict:
    data = _sample_input(row)
    return {"method": "doclens", "arm": "doclens", "sample_id": _sample_id(row),
            "dataset_index": row.get("dataset_index"), "group": row.get("group"),
            "doc_id": data["doc_id"], "question": data["question"], "input": copy.deepcopy(data),
            "predicted_answer": "", "final_answer": "", "execution_status": "failed"}


def _explicit_final(raw: str) -> bool:
    # The upstream parser falls back to the whole response. Never grade that
    # fallback when it is just an analysis or an API-error placeholder.
    return bool(re.search(r'''["'](?:prediction|final_answer)["']\s*:|(?:\*\*)?prediction(?:\*\*)?\s*:|the final answer is|<(?:answer|not_answerable)>''',
                          raw or "", flags=re.IGNORECASE))


async def _process_one(runtime: _OfficialRuntime, row: dict, output_dir: Path) -> dict:
    from src.t021.response import extract_final, outside_analysis
    from src.t021.transport import record_sample

    result = _base_result(row)
    started = time.monotonic()
    official_result: dict = {}
    recorder = None
    try:
        with record_sample("doclens", result["sample_id"], output_dir) as recorder:
            official_result = await runtime.process(row)
        raw = official_result.get("adjudicator_response", "")
        result["raw_final_response"] = raw
        parsed = extract_final(raw)
        clean, _ = outside_analysis(raw)
        if parsed.get("status") != "success" and re.search(
                r'''["'](?:prediction|final_answer)["']\s*:''', clean):
            # Preserve the official JSON-repair tolerance, but only a real final
            # field may be recovered. Its whole-response fallback is prohibited.
            import json_repair
            repaired = json_repair.loads(clean)
            if isinstance(repaired, dict):
                for field in ("prediction", "final_answer"):
                    value = repaired.get(field)
                    if isinstance(value, (str, int, float)) and not isinstance(value, bool) and str(value).strip():
                        parsed = {"answer": str(value).strip(), "status": "success",
                                  "response_type": "json_" + field,
                                  "parser_path": "doclens_json_repair_explicit_field"}
                        break
        result["final_extraction"] = parsed
        answer = parsed.get("answer", "")
        if not _explicit_final(raw) or not isinstance(answer, str) or not answer.strip():
            raise ValueError("Adjudicator response has no explicit extractable final prediction.")
        if parsed.get("status") != "success":
            raise ValueError(f"Adjudicator final extraction failed: {parsed.get('status')}")
        result.update(predicted_answer=answer.strip(), final_answer=answer.strip(),
                      response_type=parsed.get("response_type"), execution_status="success")
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["failure_kind"] = "missing_resource" if isinstance(exc, ResourceError) else "generation_or_extraction"
        result["error_traceback"] = traceback.format_exc()
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        result["seconds"] = result["elapsed_seconds"]
        if recorder is not None:
            result.update(recorder.summary())
            final_choices = [c for r in recorder.records for c in r.get('choices', [])
                             if official_result.get('adjudicator_response') and
                             (c.get('message', {}).get('content') or '').strip() == official_result['adjudicator_response'].strip()]
            result['final_finish_reason'] = final_choices[-1]['finish_reason'] if final_choices else None
            result['final_truncated'] = result['final_finish_reason'] == 'length'
        calls = runtime.stage_calls
        result.setdefault("calls", len(getattr(recorder, "records", [])))
        result["logical_stage_calls"] = len(calls)
        # Count source pages, rather than counting each localizer crop as a new
        # page. Navigation and QA exposures are reported separately; n=8 is an
        # explicit cost of the method's candidate sampling.
        result["logical_page_inputs"] = sum(len(c["pages"]) for c in calls)
        qa_exposures = sum(len(c["pages"]) * (c.get("candidate_num") or 1)
                           for c in calls if c["stage"] == "AnswerSampler")
        nav_exposures = sum(len(c["pages"]) * (c.get("candidate_num") or 1)
                            for c in calls if c["stage"] == "PageNavigator")
        result["reading_pages"] = result["qa_reading_pages"] = qa_exposures
        result["answer_page_exposures"] = qa_exposures
        result["nav_page_exposures"] = nav_exposures
        result["crop_image_exposures"] = sum(
            max(0, c["image_count"] - len(c["pages"])) * (c.get("candidate_num") or 1)
            for c in calls if c["stage"] == "AnswerSampler")
        result["reading_page_exposures"] = qa_exposures + nav_exposures
        result["unique_pages_read"] = sorted({p for c in calls for p in c["pages"]})
        reader = next((r for r in reversed(runtime.content_reads)
                       if r["input_mode"] == "use_element_localizer"), {})
        answer_pages = reader.get("pages", [])
        nav_pages = official_result.get("pgnav_all_located_pages", "[]")
        result["candidate_pages"] = [int(p) for p in re.findall(r"\d+", str(nav_pages))]
        result["pages_used"] = answer_pages
        result["pages_for_qa"] = answer_pages
        result["relevant_pages"] = result["candidate_pages"]
        result["answer_pages_used"] = answer_pages
        trace_dir = output_dir / "traces"
        trace_dir.mkdir(parents=True, exist_ok=True)
        trace_path = trace_dir / f"{_file_key(result['sample_id'])}.json.gz"
        with gzip.open(trace_path, "wt", encoding="utf-8") as handle:
            json.dump({"sample_id": result["sample_id"], "official_result": official_result,
                       "stage_calls": calls, "content_reads": runtime.content_reads,
                       "resources": runtime.resources, "source_manifest": runtime.manifest},
                      handle, ensure_ascii=False)
        result["trace_path"] = str(trace_path.resolve())
    return result


def _load_rows(path: Path) -> list[dict]:
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    rows = json.loads(text)
    if not isinstance(rows, list):
        raise ValueError("--samples must contain a JSON list or JSONL rows.")
    return rows


async def _worker(args: argparse.Namespace) -> int:
    from src.t021.transport import append, install

    install()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = _load_rows(args.samples)
    if args.limit is not None:
        rows = rows[:args.limit]
    journal = output_dir / "results.jsonl"
    done = set()
    failed = set()
    if journal.exists():
        for saved in _load_rows(journal):
            sid = str(saved["sample_id"])
            if sid in done:
                raise RuntimeError(f"Duplicate completed result for {sid}; inspect the journal.")
            done.add(sid)
            if saved.get("execution_status") != "success":
                failed.add(sid)
    requests_path = output_dir / "requests.jsonl"
    events = _load_rows(requests_path) if requests_path.exists() else []
    starts = {r["request_id"] for r in events if r["event"] == "start"}
    ends = {r["request_id"] for r in events if r["event"] == "end"}
    if starts - ends:
        raise RuntimeError("Unsettled physical requests: inspect before resuming.")
    sample_path = output_dir / "samples.jsonl"
    sample_events = _load_rows(sample_path) if sample_path.exists() else []
    unfinished = {str(r["sample_id"]) for r in sample_events if r["event"] == "start"} - done
    if unfinished:
        raise RuntimeError(f"Unsettled samples: inspect before resuming {sorted(unfinished)}")
    runtime = _OfficialRuntime(args.official_root, args.endpoint, output_dir)
    for row in rows:
        sid = _sample_id(row)
        if sid in done:
            continue
        append(sample_path, {"event": "start", "sample_id": sid, "unix": time.time()})
        result = await _process_one(runtime, row, output_dir)
        if result["execution_status"] == "success" and result["calls"] == 0:
            raise RuntimeError("Fresh DocLens answer returned without a physical request.")
        append(journal, result)
        append(sample_path, {"event": "end", "sample_id": sid, "unix": time.time()})
        done.add(sid)
        _write_json(output_dir / "latest_result.json", result)
        if result["execution_status"] != "success":
            failed.add(sid)
        print(json.dumps({k: result[k] for k in ("sample_id", "execution_status", "elapsed_seconds")}), flush=True)
    return 1 if failed & {_sample_id(row) for row in rows} else 0


def run_one(sample: dict, output_dir: Path, endpoint: str = "http://127.0.0.1:8044/v1",
            official_root: Path = DEFAULT_OFFICIAL_ROOT, python_executable: Path = DEFAULT_PYTHON,
            timeout: float | None = None) -> dict:
    """Run one sample in an isolated official-code process; preserve saved statuses.

    For a cohort use the CLI instead, which loads the upstream modules only once.
    API keys are never accepted or written by this local-vLLM adapter.
    """
    output_dir = Path(output_dir).resolve()
    single_dir = output_dir / "samples" / _file_key(_sample_id(sample))
    single_dir.mkdir(parents=True, exist_ok=True)
    request_path = single_dir / "input.json"
    _write_json(request_path, [sample])
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    command = [str(python_executable), "-m", "src.t021.doclens", "--samples", str(request_path),
               "--output-dir", str(single_dir), "--endpoint", endpoint,
               "--official-root", str(official_root)]
    with (single_dir / "worker.log").open("a", encoding="utf-8") as log:
        completed = subprocess.run(command, cwd=REPO_ROOT, env=env, stdout=log,
                                   stderr=subprocess.STDOUT, timeout=timeout, check=False)
    journal = single_dir / "results.jsonl"
    if journal.exists():
        matching = [r for r in _load_rows(journal) if str(r.get("sample_id")) == _sample_id(sample)]
        if matching:
            return matching[-1]
    raise RuntimeError(f"DocLens worker exited {completed.returncode} without a sample result; see {single_dir / 'worker.log'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8044/v1")
    parser.add_argument("--official-root", type=Path, default=DEFAULT_OFFICIAL_ROOT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--check-resources", action="store_true",
                        help="Inspect official sources and prepared pages without importing agents or making API calls.")
    args = parser.parse_args(argv)
    if args.check_resources:
        manifest = _source_manifest(args.official_root.resolve())
        rows = _load_rows(args.samples)
        if args.limit is not None:
            rows = rows[:args.limit]
        checks = [{"sample_id": _sample_id(row), **inspect_resources(row, args.official_root)} for row in rows]
        _write_json(args.output_dir / "resource_check.json", {"source_manifest": manifest, "samples": checks})
        print(json.dumps({"samples": len(checks), "ready": sum(c["ready"] for c in checks)}))
        return 0 if all(c["ready"] for c in checks) else 1
    return asyncio.run(_worker(args))


if __name__ == "__main__":
    raise SystemExit(main())
