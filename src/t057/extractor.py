"""T057 bridge to the pinned, unmodified AgenticOCR implementation.

Public API (synchronous; use a dedicated sequential worker):

    cfg = ExtractorConfig(extractor_endpoint=..., extractor_model=...,
                          mineru_endpoint=..., mineru_model=...)
    page = extract_page(sample_id=..., page_id=3, question=...,
                        image_path=..., work_dir=..., config=cfg,
                        recorder=recorder, execute=True)
    ctx = prepare_evidence_context(sample_id=..., pages=[page, ...],
                        work_dir=..., config=cfg, recorder=recorder, execute=True)

``recorder.post_json(endpoint, payload, role, stage)`` owns every physical HTTP,
durable raw request/response/usage, service identity, deadline, cumulative budget,
and exact-stage replay. It returns the original OpenAI response dictionary. Its
unknown/HTTP/budget failures MUST raise BaseException, never return dummy output.
Ordinary recorder exceptions are promoted to BridgeAbort to bypass upstream
retry handlers. This module never constructs a network client or starts a model.

Official semantic retries are retained: empty page evidence normally invokes
three episodes, malformed/overlong outputs retain the finite upstream policy,
and empty OCR retains its finite retries. These are real recorded requests, not
transport retries. All HTTP errors escape that policy. No old OCR is substituted.
The upstream MinerU content batch is serialized without changing its payloads.
The final context uses upstream RAGAgent.build_context_message, including live
15%-padded raw OCR of each final evidence bbox when use_ocr_both=True.
"""
from __future__ import annotations

import contextlib
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
from typing import Any


OFFICIAL_COMMIT = "15703444c9eadfd24ca268d57a04af7d179ec7e9"
OFFICIAL_SOURCES = {
    "src/agents/AgenticOCR.py": "9a92bb497dad318b80e941d8ff3a2a121ba16aa2cb12aeb0d5de0908f6582ca7",
    "src/agents/MinerUTool.py": "694be9a36bcd7d781822a319023990ff5b59b9812045034c94bec389dc52fed7",
    "src/agents/RAGAgent.py": "83c06281f541ea09bb4c8525320a80d9bd4458476a35f4d1d8381e25da09ae58",
    "src/utils/common.py": "94b73cad8d417a80686f17d282d341738eab477f99b5b5ef198d8fdfd557b13b",
    "src/loaders/loader_common.py": "bf9fd03e3d2f47e9b9f360d6b5757727a68a822eb1dcb30ca9dca316ec63e683",
    "src/loaders/base_loader.py": "b075092166e9fdcf7dfba995dc39282d852fb481001d3c64304615e374ebda14",
}
_LOCK = threading.RLock()


class BridgeAbort(BaseException):
    """Unknown transport/provenance/budget must not become an empty extraction."""


@dataclass(frozen=True)
class ExtractorConfig:
    extractor_endpoint: str
    extractor_model: str
    mineru_endpoint: str
    mineru_model: str
    official_root: str = "/home/yzx/doct/artifacts/AgenticOCR-T057"
    dependencies_path: str = "/home/yzx/doct/artifacts/T057/extractor_deps"
    max_tokens: int = 8192
    max_rounds: int = 10
    max_image_size: int = 2048
    max_page_pixels: int = 1024 * 1024
    max_crop_pixels: int = 512 * 512
    seed: int | None = None

    def validate(self):
        for key in ("extractor_endpoint", "extractor_model", "mineru_endpoint", "mineru_model"):
            if not isinstance(getattr(self, key), str) or not getattr(self, key):
                raise ValueError(f"Missing explicit {key}")
        for key in ("max_tokens", "max_rounds", "max_image_size", "max_page_pixels", "max_crop_pixels"):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"Invalid {key}")
        if self.max_rounds != 10 or self.max_image_size != 2048:
            raise ValueError("T057 retains the official ten-round / 2048 image-size contract")
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("Invalid seed")


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).hexdigest()


def _save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def source_inventory(config: ExtractorConfig) -> dict:
    """Read-only inventory; include these paths in the root's source freeze."""
    config.validate()
    root = Path(config.official_root).resolve()
    head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if head != OFFICIAL_COMMIT:
        raise BridgeAbort("Official checkout commit differs")
    sources = {}
    for rel, expected in OFFICIAL_SOURCES.items():
        path = root / rel
        if _sha(path) != expected:
            raise BridgeAbort(f"Official source changed: {path}")
        sources[str(path)] = expected
    deps = Path(config.dependencies_path).resolve()
    for package in ("mineru_vl_utils", "httpx_retries", "aiofiles"):
        files = sorted((deps / package).rglob("*.py"))
        if not files:
            raise BridgeAbort(f"Missing isolated dependency {package}")
        sources.update({str(p): _sha(p) for p in files})
    sources[str(Path(__file__).resolve())] = _sha(__file__)
    return {"official_commit": head, "sources": sources, "mineru_vl_utils_version": "0.1.20"}


def _load_official(config):
    inventory = source_inventory(config)
    deps = str(Path(config.dependencies_path).resolve())
    if deps not in sys.path:
        sys.path.insert(0, deps)
    import mineru_vl_utils
    if mineru_vl_utils.__version__ != "0.1.20":
        raise BridgeAbort("MinerU client version differs from the official dependency")
    if not Path(mineru_vl_utils.__file__).resolve().is_relative_to(Path(deps)):
        raise BridgeAbort("An unbound MinerU dependency was already imported")
    root = Path(config.official_root)
    # Temporarily satisfy upstream absolute imports; never replace repository src.
    names = ["src.agents", "src.utils", "src.loaders", "src.utils.common",
             "src.agents.MinerUTool", "src.loaders.base_loader"]
    saved = {n: sys.modules.get(n) for n in names}
    try:
        for name in ("src.agents", "src.utils", "src.loaders"):
            package = ModuleType(name)
            package.__path__ = [str(root / name.replace(".", "/"))]
            sys.modules[name] = package

        def load(key, rel, alias=None):
            name = "_t057_upstream_" + key
            spec = importlib.util.spec_from_file_location(name, root / rel)
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            if alias:
                sys.modules[alias] = module
            spec.loader.exec_module(module)
            return module

        common = load("common", "src/utils/common.py", "src.utils.common")
        tool = load("tool", "src/agents/MinerUTool.py", "src.agents.MinerUTool")
        base = load("base", "src/loaders/base_loader.py", "src.loaders.base_loader")
        agent = load("agent", "src/agents/AgenticOCR.py")
        loader = load("loader", "src/loaders/loader_common.py")
        rag = load("rag", "src/agents/RAGAgent.py")
        return SimpleNamespace(common=common, tool=tool, base=base, agent=agent,
                               loader=loader, rag=rag, inventory=inventory)
    finally:
        for name, value in saved.items():
            if value is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = value


class _Session:
    def __init__(self, recorder, config, work_dir, prefix):
        self.recorder, self.config = recorder, config
        self.work_dir = Path(work_dir)
        self.prefix = prefix
        self.events = []
        self.requests = []
        self.phase = "initial"
        self.counter = 0
        self.work_dir.mkdir(parents=True, exist_ok=True)

    @contextlib.contextmanager
    def in_phase(self, phase):
        previous = self.phase
        self.phase = phase
        try:
            yield
        finally:
            self.phase = previous

    def event(self, kind, **data):
        row = {"event": kind, "unix": time.time(), "phase": self.phase, **data}
        self.events.append(row)
        with (self.work_dir / "events.jsonl").open("a") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def post(self, role, payload, suffix):
        self.counter += 1
        stage = f"{self.prefix}/{self.phase}/{suffix}/http{self.counter:05d}"
        endpoint = getattr(self.config, role + "_endpoint")
        self.event("http_dispatch", role=role, stage=stage, payload_sha256=_digest(payload))
        try:
            raw = self.recorder.post_json(endpoint, payload, role, stage)
        except Exception as exc:
            self.event("recorder_exception_promoted", role=role, stage=stage,
                       exception_type=type(exc).__name__)
            raise BridgeAbort(f"Recorder exception at {stage}; do not retry") from exc
        # BaseException intentionally passes directly through every upstream catch.
        if not isinstance(raw, dict):
            raise BridgeAbort(f"Recorder did not return original response at {stage}")
        usage = raw.get("usage")
        if not isinstance(usage, dict) or any(type(usage.get(k)) is not int or usage[k] < 0
                for k in ("prompt_tokens", "completion_tokens", "total_tokens")):
            raise BridgeAbort(f"Response usage unresolved at {stage}")
        choices = raw.get("choices")
        if not isinstance(choices, list) or len(choices) != 1:
            raise BridgeAbort(f"Invalid response choices at {stage}")
        self.requests.append({"stage": stage, "role": role, "usage": usage,
                              "response_id": raw.get("id"), "response_sha256": _digest(raw),
                              "finish_reason": choices[0].get("finish_reason")})
        self.event("http_received", **self.requests[-1])
        return raw


def _mineru(session):
    """Official MinerU helper + original HTTP body builder, recorded transport."""
    import mineru_vl_utils.mineru_client as mc
    from mineru_vl_utils.vlm_client.http_client import HttpVlmClient
    from mineru_vl_utils.vlm_client.base_client import VlmClient
    from mineru_vl_utils.vlm_client.utils import get_png_bytes
    from PIL import Image

    class RecordedVLM(HttpVlmClient):
        def __init__(self, **kw):
            VlmClient.__init__(self, system_prompt=kw["system_prompt"], allow_truncated_content=True)
            self.model_name = session.config.mineru_model
            self.debug = False

        def predict(self, image, prompt="", sampling_params=None, priority=None):
            if isinstance(image, Image.Image):
                image, image_format = get_png_bytes(image), "png"
            elif isinstance(image, bytes):
                image_format = None
            else:
                raise BridgeAbort("MinerU bridge forbids hidden URL or filesystem resource loading")
            body = self.build_request_body(self.system_prompt, image, prompt, sampling_params,
                                           image_format, priority)
            suffix = "layout" if "Layout Detection" in prompt else "content"
            raw = session.post("mineru", body, suffix)
            try:
                return self.get_response_content(raw)
            except Exception as exc:
                raise BridgeAbort("MinerU received invalid response; do not retry") from exc

        def batch_predict(self, images, prompts="", sampling_params=None, priority=None):
            from collections.abc import Sequence
            count = len(images)
            prompts = [prompts] * count if isinstance(prompts, str) else prompts
            sampling_params = (sampling_params if isinstance(sampling_params, Sequence)
                               else [sampling_params] * count)
            priority = priority if isinstance(priority, Sequence) else [priority] * count
            if not (len(prompts) == len(sampling_params) == len(priority) == count):
                raise BridgeAbort("MinerU content batch shape mismatch")
            return [self.predict(*args) for args in zip(images, prompts, sampling_params, priority)]

    original = mc.new_vlm_client
    mc.new_vlm_client = lambda **kw: RecordedVLM(**kw)
    try:
        # No HTTP constructor / model-discovery request: root owns model identity.
        return mc.MinerUClient(backend="http-client", model_name=session.config.mineru_model,
                              server_url=session.config.mineru_endpoint,
                              max_retries=0, max_concurrency=1, use_tqdm=False)
    finally:
        mc.new_vlm_client = original


def _tool(modules, session):
    class TrackedTool(modules.tool.ImageZoomOCRTool):
        def _get_mineru_client(self):
            return _mineru(session)

        def call(self, tool_call, image_path):
            index = sum(e["event"] == "tool_start" for e in session.events) + 1
            session.event("tool_start", tool_index=index, tool_call=tool_call,
                          source_image_sha256=_sha(image_path))
            with session.in_phase(f"{session.phase}/tool{index:03d}"):
                result = super().call(tool_call, image_path)
            crop = (result[1] if result and result[0] and len(result) >= 2
                    and isinstance(result[1], str) and Path(result[1]).is_file() else None)
            session.event("tool_end", tool_index=index, result=result,
                          crop_sha256=_sha(crop) if crop else None)
            return result

    return TrackedTool(work_dir=str(session.work_dir / "tool_crops"),
                       mineru_server_url=session.config.mineru_endpoint,
                       mineru_model_path=session.config.mineru_model)


def _valid_evidence(items):
    if not isinstance(items, list):
        return False
    for item in items:
        if not isinstance(item, dict) or not isinstance(item.get("evidence"), str):
            return False
        bbox = item.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            return False
        if any(type(v) not in (float, int) or not math.isfinite(v) or not 0 <= v <= 1000 for v in bbox):
            return False
        if bbox[0] >= bbox[2] or bbox[1] >= bbox[3]:
            return False
    return True


def _parse_final(modules, raw):
    """Author parse attempts for diagnostics only; do not change its output."""
    if not isinstance(raw, str):
        return None
    source = modules.loader._extract_json_array_string(raw)
    for candidate in (source, source.replace("\n", "\\n").replace("\t", "\\t"),
                      source.replace("\\", "\\\\")):
        try:
            return json.loads(candidate)
        except (ValueError, TypeError):
            pass
    return None


def _parse_diagnostic(modules, raw, final, evidence):
    """Distinguish author's explicit [] from default/error fallback to []."""
    parsed = _parse_final(modules, raw)
    if final is None:
        status = "agent_no_final_output"
    elif not re.search(r"```json\s*(.*?)\s*```", raw, re.DOTALL) and not (
            "[" in raw and "]" in raw):
        status = "no_array_defaulted_empty"
    elif parsed is None:
        status = "parse_failure_empty_fallback"
    elif not modules.loader.is_valid_extracted_data(parsed):
        status = "invalid_list_empty_fallback"
    elif not parsed:
        status = "explicit_empty"
    else:
        status = "parsed_evidence"
    return {"parse_status": status,
            "parse_defaulted_empty": evidence == [] and status != "explicit_empty",
            "empty_reason": status if evidence == [] else None,
            "agent_returned_final": final is not None}


def _prepare_operation(work_dir, identity):
    work = Path(work_dir)
    result = work / "result.json"
    if result.exists():
        saved = json.loads(result.read_text())
        if saved.get("identity") != identity:
            raise BridgeAbort("Existing operation belongs to another input/config/source")
        for asset in saved.get("assets", []):
            if _sha(asset["path"]) != asset["sha256"]:
                raise BridgeAbort("Completed extraction asset changed")
        return saved
    if (work / "started.json").exists():
        raise BridgeAbort("Unfinished extraction/context operation exists; explicit audited recovery required")
    work.mkdir(parents=True, exist_ok=True)
    _save(work / "started.json", {"identity": identity, "unix": time.time()})
    return None


def extract_page(*, sample_id: str, page_id: int, question: str, image_path: str,
                 work_dir: str, config: ExtractorConfig, recorder: Any,
                 execute: bool = False) -> dict:
    """Run the official per-page extractor, retaining all finite semantic retries.

    No GT, old answer, support page annotation, or evaluator input is accepted.
    ``page_id`` is only a provenance identifier; it is not added to the model prompt.
    Each page must use its own immutable work_dir. A completed result is reused;
    an unfinished operation is blocked instead of silently re-running paid calls.
    """
    if not execute:
        raise ValueError("extract_page requires execute=True")
    if type(page_id) is not int or page_id < 1 or not isinstance(question, str) or not question.strip():
        raise ValueError("Invalid public page input")
    if not isinstance(sample_id, str) or not sample_id:
        raise ValueError("Missing sample_id")
    with _LOCK:
        modules = _load_official(config)
        image_path = str(Path(image_path).resolve())
        identity = {"sample_id": sample_id, "page_id": page_id, "question": question,
                    "image_path": image_path, "image_sha256": _sha(image_path),
                    "config": asdict(config), "source_inventory_sha256": _digest(modules.inventory)}
        cached = _prepare_operation(work_dir, identity)
        if cached is not None:
            return cached
        session = _Session(recorder, config, work_dir, f"page{page_id:04d}")
        outputs = []

        class CompletionProxy:
            def create(self, **payload):
                payload["max_tokens"] = config.max_tokens
                if config.seed is not None:
                    payload["seed"] = config.seed
                raw = session.post("extractor", payload, "agent")
                content = raw["choices"][0].get("message", {}).get("content")
                if not isinstance(content, str):
                    raise BridgeAbort("Extractor returned non-text content")
                return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])

        class TrackedAgent(modules.agent.AgenticOCR):
            def run_agent(self, user_text, image_paths=None, max_rounds=10, uid=1):
                episode = len(outputs) + 1
                with session.in_phase(f"episode{episode:03d}"):
                    session.event("episode_start", episode=episode)
                    result = super().run_agent(user_text, image_paths, config.max_rounds, uid)
                    outputs.append(result)
                    session.event("episode_end", episode=episode, official_output=result)
                    return result

        # Skip OpenAI.__init__ entirely; upstream methods use only these fields.
        agent = TrackedAgent.__new__(TrackedAgent)
        agent.model_name = config.extractor_model
        agent.max_image_size = config.max_image_size
        agent.client = SimpleNamespace(chat=SimpleNamespace(completions=CompletionProxy()))
        agent.tool = _tool(modules, session)
        # Exact author outer loop: empty [] reaches three episodes; invalid/long
        # output follows bounded upstream policy and the recorder's hard caps.
        evidence = modules.loader.run_extractor_with_optional_judger(
            query=question, image_path=image_path, extractor=agent, judger=None,
            page_id=str(page_id), max_retry=5)
        final = outputs[-1] if outputs and isinstance(outputs[-1], dict) else None
        raw_final = final["predictions"][-1]["content"] if final and final.get("predictions") else ""
        # Accept exactly the upstream loader's result, including its fallback [].
        # Additional parse/schema checks are diagnostics, never accuracy filters.
        valid = modules.loader.is_valid_extracted_data(evidence)
        parse_diagnostic = _parse_diagnostic(modules, raw_final, final, evidence)
        strict_schema_valid = _valid_evidence(evidence)
        elements = []
        if valid:
            elements = modules.loader.extract_page_elements_from_data(
                evidence, image_path, str(Path(work_dir) / "final_crops"),
                corpus_id=f"page_{page_id}.png", corpus_path=image_path)
        result = {"identity": identity, "sample_id": sample_id, "page_id": page_id,
                  "status": "success" if valid else "known_extraction_failure",
                  "evidence": evidence, "empty_evidence": valid and not evidence,
                  **parse_diagnostic,
                  "strict_schema_valid": strict_schema_valid,
                  "schema_issues": ([] if strict_schema_valid else
                      ["Upstream list-of-dict accepted; malformed/missing evidence or bbox retains upstream conversion/fallback"]),
                  "elements": [e.to_dict() for e in elements], "official_outputs": outputs,
                  "raw_final_response": raw_final, "episodes": len(outputs),
                  "tool_events": session.events, "requests": session.requests,
                  "assets": [{"path": image_path, "sha256": _sha(image_path)}],
                  "provenance": modules.inventory, "completed_unix": time.time()}
        for output in outputs:
            for path in output.get("images", []) if isinstance(output, dict) else []:
                result["assets"].append({"path": path, "sha256": _sha(path)})
        result["assets"].extend({"path": e.crop_path, "sha256": _sha(e.crop_path)} for e in elements)
        _save(Path(work_dir) / "result.json", result)
        return result


def prepare_evidence_context(*, sample_id: str, pages: list[dict], work_dir: str,
                             config: ExtractorConfig, recorder: Any,
                             execute: bool = False) -> dict:
    """Build the author's page+crop+live raw OCR+model-comments context.

    Pages with no extracted elements are omitted, as upstream. No answer model
    call or custom QA prompt is added. Return ``content`` for the root reader.
    """
    if not execute:
        raise ValueError("prepare_evidence_context requires execute=True")
    with _LOCK:
        modules = _load_official(config)
        for page in pages:
            if page.get("sample_id") != sample_id or page.get("status") != "success":
                raise BridgeAbort("Context cannot silently omit failed or mismatched page extraction")
            if page.get("identity", {}).get("config") != asdict(config):
                raise BridgeAbort("Context configuration differs from page extraction")
            for asset in page.get("assets", []):
                if _sha(asset["path"]) != asset["sha256"]:
                    raise BridgeAbort("Extraction image/crop changed before context building")
        if len({p["page_id"] for p in pages}) != len(pages):
            raise BridgeAbort("Duplicate page extraction in context")
        identity = {"sample_id": sample_id, "page_result_sha256": [_digest(p) for p in pages],
                    "config": asdict(config), "source_inventory_sha256": _digest(modules.inventory)}
        cached = _prepare_operation(work_dir, identity)
        if cached is not None:
            return cached
        session = _Session(recorder, config, work_dir, "evidence_context")
        elements = [modules.base.PageElement(**el) for page in pages for el in page["elements"]]

        class TrackedBbox(modules.tool.MinerUBboxExtractor):
            def _get_mineru_client(self):
                return _mineru(session)

            def extract_content_str(self, image_path, bbox, padding_ratio=0.15):
                index = sum(e["event"] == "final_bbox_start" for e in session.events) + 1
                with session.in_phase(f"final_bbox{index:03d}"):
                    session.event("final_bbox_start", image_path=image_path, bbox=bbox,
                                  padding_ratio=padding_ratio, image_sha256=_sha(image_path))
                    value = super().extract_content_str(image_path, bbox, padding_ratio)
                    session.event("final_bbox_end", raw_ocr=value)
                    return value

        rag = modules.rag.RAGAgent.__new__(modules.rag.RAGAgent)
        rag.use_page, rag.use_crop, rag.use_ocr, rag.use_ocr_both = True, True, True, True
        rag.use_page_ocr, rag.use_ocr_raw = False, False
        rag.max_page_pixels, rag.max_crop_pixels = config.max_page_pixels, config.max_crop_pixels
        old = modules.rag.MinerUBboxExtractor
        modules.rag.MinerUBboxExtractor = lambda: TrackedBbox(config.mineru_endpoint, config.mineru_model)
        try:
            content = rag.build_context_message(elements)
        finally:
            modules.rag.MinerUBboxExtractor = old
        result = {"identity": identity, "sample_id": sample_id, "status": "success",
                  "content": content, "content_sha256": _digest(content),
                  "evidence_pages": [p["page_id"] for p in pages if p["elements"]],
                  "empty_pages": [p["page_id"] for p in pages if not p["elements"]],
                  "explicit_empty_pages": [p["page_id"] for p in pages
                      if p.get("parse_status") == "explicit_empty"],
                  "parse_defaulted_empty_pages": [p["page_id"] for p in pages
                      if p.get("parse_defaulted_empty")],
                  "element_count": len(elements),
                  "image_count": sum(c.get("type") == "image_url" for c in content),
                  "requests": session.requests, "tool_events": session.events,
                  "assets": [a for p in pages for a in p["assets"]],
                  "provenance": modules.inventory, "completed_unix": time.time()}
        _save(Path(work_dir) / "result.json", result)
        return result
