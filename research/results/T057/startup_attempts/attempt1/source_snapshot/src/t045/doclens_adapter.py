"""T045 bridge to the installed official DocLens implementation.

Call ``await run(sample, config, recorder)`` in a dedicated, sequential DocLens
worker using its existing virtual environment. ``recorder.complete(payload,
stage=..., attempt=...)`` must return an OpenAI chat-completion dictionary and
own all HTTP, persistence, normalization, and budget enforcement. This module
never creates a network client or writes an experiment artifact.

The original OCR navigation, 50-page chunking, element-localizer resources,
candidate sampling, adjudication, initial image scaling and empty-candidate
retry behavior remain in the installed code. Fatal HTTP/budget/unknown-outcome
exceptions must derive directly from BaseException so the upstream retry loop
cannot swallow them. Disabling its HTTP-error retries is an explicit T045
transport-policy departure; no method prompt or sampling count is rewritten.
"""
from __future__ import annotations

from contextvars import ContextVar
import importlib
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace
from typing import Any

from src.t021.doclens import DEFAULT_OFFICIAL_ROOT, _source_manifest, inspect_resources
from src.t021_revision.response import PARSER_VERSION, extract_final


class AdapterProtocolFailure(BaseException):
    """A received recorder response cannot safely enter upstream retry logic."""


_ACTIVE = False
_CALL = ContextVar("t045_doclens_call", default=None)


def public_input(sample: dict) -> dict:
    source = sample.get("input", sample)
    if not isinstance(source, dict):
        raise ValueError("DocLens input must be a mapping")
    if not isinstance(source.get("doc_id"), str) or not source["doc_id"]:
        raise ValueError("DocLens requires a document filename")
    if Path(source["doc_id"]).name != source["doc_id"]:
        raise ValueError("DocLens document must be a filename, not a path")
    if not isinstance(source.get("question"), str) or not source["question"].strip():
        raise ValueError("DocLens requires a nonempty question")
    return {"doc_id": source["doc_id"], "question": source["question"]}


def _settings(config: dict) -> dict:
    """Only explicitly exposed algorithm settings are read from the plan."""
    local = dict(config.get("doclens") or {})
    effective = dict(
        official_root=str(Path(local.get("official_root", config.get(
            "official_root", DEFAULT_OFFICIAL_ROOT))).resolve()),
        phase1_candidate_num=local.get("phase1_candidate_num", config.get("phase1_candidate_num", 8)),
        phase2_candidate_num=local.get("phase2_candidate_num", config.get("phase2_candidate_num", 8)),
        temperature=local.get("temperature", config.get("temperature", 0.7)),
        model_name="qwen3.5-9b",
        model_alias=config.get("model_alias", "docmemo-model"),
        seed=config.get("seed"),
    )
    for key in ("phase1_candidate_num", "phase2_candidate_num"):
        if type(effective[key]) is not int or effective[key] < 1:
            raise ValueError(f"Invalid DocLens {key}")
    if isinstance(effective["temperature"], bool) or not isinstance(effective["temperature"], (int, float)):
        raise ValueError("Invalid DocLens temperature")
    return effective


def _pages(content: list[dict]) -> list[int]:
    result = []
    for part in content:
        if part.get("type") == "text":
            match = re.search(r"Screenshot of page\s+(\d+)", part.get("text", ""))
            if match:
                result.append(int(match.group(1)))
    return result


def _normal_content(value: Any) -> str:
    """Match the installed generation helper's content normalization."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(part if isinstance(part, str) else str(part["text"])
                       if isinstance(part, dict) and "text" in part else str(part)
                       for part in value)
    return str(value)


def _completion_object(raw: dict) -> SimpleNamespace:
    if not isinstance(raw, dict) or not isinstance(raw.get("choices"), list):
        raise AdapterProtocolFailure("Recorder must return a chat-completion dictionary")
    usage = raw.get("usage")
    if not isinstance(usage, dict):
        raise AdapterProtocolFailure("Returned completion has unknown usage; do not retry")
    total = usage.get("total_tokens")
    if total is None and all(type(usage.get(k)) is int for k in ("prompt_tokens", "completion_tokens")):
        total = usage["prompt_tokens"] + usage["completion_tokens"]
    if type(total) is not int or total < 0:
        raise AdapterProtocolFailure("Returned completion has invalid usage; do not retry")
    choices = []
    for choice in raw["choices"]:
        if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
            raise AdapterProtocolFailure("Returned completion has invalid choices; do not retry")
        choices.append(SimpleNamespace(
            index=choice.get("index"), finish_reason=choice.get("finish_reason"),
            message=SimpleNamespace(content=choice["message"].get("content"))))
    return SimpleNamespace(choices=choices, usage=SimpleNamespace(total_tokens=total))


class _CompletionProxy:
    def __init__(self, recorder: Any, settings: dict):
        self.recorder = recorder
        self.settings = settings
        self.responses: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    async def create(self, **kwargs):
        call = _CALL.get()
        if call is None:
            raise AdapterProtocolFailure("DocLens generation escaped its stage context")
        payload = dict(kwargs)
        payload["model"] = self.settings["model_alias"]
        # The parent recorder applies the common max_tokens/native-thinking
        # contract at the actual dispatch boundary and saves the actual wire.
        if self.settings["seed"] is not None:
            payload["seed"] = self.settings["seed"]
        call["attempts"] += 1
        raw = await self.recorder.complete(payload, stage=call["stage_id"], attempt=call["attempts"])
        completion = _completion_object(raw)
        self.responses.append({"stage_id": call["stage_id"], "stage": call["stage"],
                               "attempt": call["attempts"], "response": raw})
        return completion


def _load_official(root: Path):
    # Upstream absolute imports would otherwise silently pick this repository's
    # own utils/prompts. Fail closed instead of mixing implementations.
    for name in ("agents", "prompts", "utils"):
        if name in sys.modules:
            module_path = Path(getattr(sys.modules[name], "__file__", "") or "/").resolve()
            if not module_path.is_relative_to(root):
                raise RuntimeError(f"DocLens requires an isolated worker: {name} already imported")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    return SimpleNamespace(
        generation=importlib.import_module("utils.generation_utils"),
        processor=importlib.import_module("utils.doclens_processor"),
        prompts=importlib.import_module("prompts.agent_prompts"),
        base=importlib.import_module("agents.base_agent"),
        navigator=importlib.import_module("agents.page_navigator_agent"),
        sampler=importlib.import_module("agents.answer_sampler_agent"),
        adjudicator=importlib.import_module("agents.adjudicator_agent"),
    )


async def run(sample: dict, config: dict, recorder: Any) -> dict:
    """Run one real sample; fatal recorder exceptions deliberately propagate.

    The return contains all official outputs and stage/resource metadata for the
    caller's artifact storage. Only ``doc_id`` and ``question`` enter DocLens.
    No ground-truth support, answer, old prediction or score enters its agents.
    """
    global _ACTIVE
    if _ACTIVE:
        raise RuntimeError("DocLens adapter supports sequential samples in an isolated worker")
    data = public_input(sample)
    settings = _settings(config)
    root = Path(settings["official_root"])
    manifest = _source_manifest(root)
    resources = inspect_resources(data, root)
    if not resources["ready"]:
        raise ValueError("DocLens source resources are incomplete")
    modules = _load_official(root)
    proxy = _CompletionProxy(recorder, settings)
    stage_calls, content_reads = [], []
    original_client = modules.generation._get_qwen_client
    original_content = modules.generation.get_doc_content_list_async
    original_call = modules.base.BaseAgent.call_llm_with_retry_async

    async def content(*args, **kwargs):
        value = await original_content(*args, **kwargs)
        content_reads.append(dict(input_pages=kwargs.get("input_pages"), input_mode=kwargs.get("input_mode"),
                                  pages=_pages(value), image_count=sum(p.get("type") == "image" for p in value)))
        return value

    async def call(agent, *args, **kwargs):
        value = kwargs.get("content_list", args[0] if args else [])
        stage = type(agent).__name__
        entry = dict(stage=stage, stage_id=f"doclens/{len(stage_calls):03d}/{stage}",
                     pages=_pages(value), candidate_num=kwargs.get("candidate_num"),
                     temperature=kwargs.get("temperature"), attempts=0,
                     image_count=sum(p.get("type") == "image" for p in value))
        stage_calls.append(entry)
        token = _CALL.set(entry)
        try:
            return await original_call(agent, *args, **kwargs)
        finally:
            _CALL.reset(token)

    # The real ExpConfig.__post_init__ changes TZ and mkdirs an old results
    # directory. Its method-visible attributes are supplied without those
    # unrelated process/filesystem side effects.
    exp = SimpleNamespace(
        phase1_input_pages="all", phase1_input_mode="use_ocr",
        phase1_candidate_num=settings["phase1_candidate_num"],
        phase2_input_pages="pgnav_all_located_pages", phase2_input_mode="use_element_localizer",
        phase2_candidate_num=settings["phase2_candidate_num"], dataset_name="MMLongBenchDoc",
        model_name="qwen3.5-9b", phase_name="end2end", temperature=settings["temperature"],
        exp_name="t045", timestamp="t045", work_dir=root)
    def agent(cls, prompt):
        return cls(model_name=exp.model_name, system_prompt=prompt, exp_config=exp)
    processor = modules.processor.DocLensProcessor(
        exp_config=exp,
        page_navigator=agent(modules.navigator.PageNavigator, modules.prompts.PAGE_NAVIGATOR_SYSTEM_PROMPT),
        answer_sampler=agent(modules.sampler.AnswerSampler, modules.prompts.ANSWER_SAMPLER_SYSTEM_PROMPT),
        adjudicator=agent(modules.adjudicator.Adjudicator, modules.prompts.ADJUDICATOR_SYSTEM_PROMPT),
        vanilla_reader=None)
    _ACTIVE = True
    started = time.monotonic()
    modules.generation._get_qwen_client = lambda: proxy
    modules.generation.get_doc_content_list_async = content
    modules.base.BaseAgent.call_llm_with_retry_async = call
    try:
        official = await processor.process_single_document(data)
    finally:
        modules.generation._get_qwen_client = original_client
        modules.generation.get_doc_content_list_async = original_content
        modules.base.BaseAgent.call_llm_with_retry_async = original_call
        _ACTIVE = False
    raw = official.get("adjudicator_response", "")
    matching = [choice for record in proxy.responses if record["stage"] == "Adjudicator"
                for choice in record["response"]["choices"]
                if _normal_content(choice["message"].get("content")) == raw]
    finish = matching[-1].get("finish_reason") if matching else None
    parsed = extract_final(raw, finish_reason=finish)
    reader = next((item for item in reversed(content_reads) if item["input_mode"] == "use_element_localizer"), {})
    qa_exposures = sum(len(item["pages"]) * (item["candidate_num"] or 1)
                       for item in stage_calls if item["stage"] == "AnswerSampler")
    nav_exposures = sum(len(item["pages"]) * (item["candidate_num"] or 1)
                        for item in stage_calls if item["stage"] == "PageNavigator")
    return dict(
        sample_id=sample.get("sample_id", sample.get("id")), method="doclens", input=public_input(sample),
        execution_status="success" if parsed["status"] == "success" else "failed",
        predicted_answer=parsed["answer"], final_answer=parsed["answer"], raw_final_response=raw,
        final_finish_reason=finish, final_truncated=finish == "length", final_extraction=parsed,
        terminal_parser=PARSER_VERSION, elapsed_seconds=time.monotonic()-started,
        candidate_pages=[int(page) for page in re.findall(r"\d+", str(official.get("pgnav_all_located_pages", "[]")))],
        pages_for_qa=reader.get("pages", []), reading_pages=qa_exposures,
        answer_page_exposures=qa_exposures, nav_page_exposures=nav_exposures,
        logical_stage_calls=len(stage_calls), adapter_completion_calls=len(proxy.responses),
        official_result=official, stage_calls=stage_calls, content_reads=content_reads,
        resources=resources, source_manifest=manifest, effective_doclens_config=settings,
        policy_deviations=["fatal physical HTTP/unknown-outcome/budget exceptions bypass upstream retries",
                           "T021 terminal-v2 extraction; common dispatch normalization owned by recorder"],
    )
