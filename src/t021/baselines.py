"""Fresh T021 adapters around the original SD, legacy SDP and DocMemo agents.

Run exactly one method in each worker process: the upstream repositories reuse
the Python package names ``agent``, ``modules``, ``pipeline`` and ``utils``.
Only model transport, terminal extraction, CPU embedding placement and physical
image/label alignment are adapted. Navigation prompts and agent decisions stay
with their respective implementations. Generated model responses are never
loaded from historical experiment files.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import importlib
import json
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
ART = Path("/home/yzx/doct/artifacts")
SOURCES = {"sd": ART / "SimpleDoc", "sdp": ROOT, "docmemo": ART / "DocMemo"}
_METHOD = None
_MODULES = None
_EMBEDDING = None
_EVENTS = None
_RUN_LOCK = threading.Lock()
_EMBEDDING_LOCK = threading.Lock()


def _emit(event, **fields):
    if _EVENTS is not None:
        _EVENTS.append({"event": event, **fields})


def _module_commit(path):
    import subprocess
    return subprocess.check_output(
        ["git", "-C", str(path), "rev-parse", "HEAD"], text=True
    ).strip()


def _cpu_embedding():
    """Load one static query encoder per worker, never a new one per question."""
    global _EMBEDDING
    if _EMBEDDING is None:
        import torch
        from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

        torch.set_num_threads(4)
        model_path = str(ART / "models/colqwen2.5-v0.2")
        processor = ColQwen2_5_Processor.from_pretrained(
            model_path, local_files_only=True
        )
        model = ColQwen2_5.from_pretrained(
            model_path, torch_dtype=torch.float32, local_files_only=True,
            trust_remote_code=True,
        ).to("cpu").eval()

        # Upstream score_multi_vector defaults to auto device (CUDA if visible).
        # Both operands must use the CPU encoder dtype, including cached pages.
        score = processor.score_multi_vector

        def cpu_score(queries, pages, *args, **kwargs):
            def cpu(value):
                if isinstance(value, torch.Tensor):
                    return value.to(device="cpu", dtype=torch.float32)
                return [item.to(device="cpu", dtype=torch.float32) for item in value]

            kwargs["device"] = "cpu"
            return score(cpu(queries), cpu(pages), *args, **kwargs)

        processor.score_multi_vector = cpu_score
        _EMBEDDING = (model, processor)
    return _EMBEDDING


def _load(method):
    global _METHOD, _MODULES
    if _METHOD is not None:
        if method != _METHOD:
            raise RuntimeError("Use a separate worker process for each baseline method")
        return _MODULES
    source = SOURCES[method]
    # A caller may have imported local helpers before starting its worker. Drop
    # only the four upstream namespaces, then bind and verify the chosen source.
    for name in list(sys.modules):
        if name.split(".", 1)[0] in {"agent", "modules", "pipeline", "utils"}:
            del sys.modules[name]
    sys.path.insert(0, str(source))
    ra = importlib.import_module("agent.retriever_agent")
    rs = importlib.import_module("agent.reasoning_agent")
    controller = importlib.import_module("pipeline.groupchat_controller")
    for module in (ra, rs, controller):
        if not Path(module.__file__).resolve().is_relative_to(source.resolve()):
            raise RuntimeError(f"Wrong baseline module source: {module.__file__}")
    _METHOD = method
    _MODULES = (ra, rs, controller)
    if method in {"sd", "sdp"}:
        _patch_simpledoc(method, ra, rs)
    else:
        _patch_docmemo(ra, rs)
    return _MODULES


def _patch_simpledoc(method, ra, rs):
    from src.t021.response import postprocess_answer

    rs.postprocess_answer = postprocess_answer
    retrieve = ra.query_llm_for_page_retrieval
    render = rs.convert_pdf_pages_to_base64_images
    answer = rs.query_llm_with_images
    rendered = {}

    def retrieve_traced(*args, **kwargs):
        question = kwargs.get("question", args[0] if args else None)
        summaries = kwargs.get("page_summaries", args[1] if len(args) > 1 else {})
        _emit("candidates", question_used=question,
              candidates=[int(page) for page in summaries],
              candidate_source=("cached_original_query_colqwen_top30" if method == "sdp"
                                else "live_colqwen_cpu_top30"))
        message = retrieve(*args, **kwargs)
        _emit("retrieval_raw", raw_content=getattr(message, "content", None))
        return message

    def render_aligned(pdf_path, page_numbers, image_dpi, extract_text=False):
        import fitz

        requested = list(page_numbers)
        with fitz.open(pdf_path) as pdf:
            count = pdf.page_count
        indices, seen = [], set()
        for index, page in enumerate(requested):
            if isinstance(page, int) and 1 <= page <= count and page not in seen:
                seen.add(page)
                indices.append(index)
        pages = [requested[index] for index in indices]
        images, texts = [], []
        for page in pages:
            page_images, page_text = render(pdf_path, [page], image_dpi, extract_text)
            if len(page_images) != 1:
                raise RuntimeError(f"Failed to render selected page {page}: {pdf_path}")
            images.extend(page_images)
            texts.extend(page_text)
        rendered.clear()
        rendered.update(indices=indices, pages=pages, requested=requested)
        _emit("qa_images", requested_pages=requested, pages_for_qa=pages,
              image_physical_pages=pages,
              image_sha256=[hashlib.sha256(base64.b64decode(item)).hexdigest()
                            for item in images],
              alignment_repair="preserve selected order; remove invalid/duplicate labels",
              order_changed_from_legacy=pages != sorted(set(pages)),
              removed_labels=len(requested) - len(pages), image_dpi=image_dpi)
        return images, texts

    def answer_traced(*args, **kwargs):
        positional = list(args)
        labels = kwargs.get("original_page_numbers", positional[6] if len(positional) > 6 else [])
        texts = kwargs.get("page_texts", positional[7] if len(positional) > 7 else None)
        if list(labels) != rendered.get("requested"):
            raise RuntimeError("QA image trace does not match requested page labels")
        aligned_labels = rendered["pages"]
        aligned_texts = ([texts[index] if index < len(texts) else ""
                          for index in rendered["indices"]] if texts is not None else None)
        if len(positional) > 6:
            positional[6] = aligned_labels
        else:
            kwargs["original_page_numbers"] = aligned_labels
        if len(positional) > 7:
            positional[7] = aligned_texts
        else:
            kwargs["page_texts"] = aligned_texts
        _emit("qa_input", question_used=kwargs.get("question", positional[0] if positional else None),
              pages_for_qa=aligned_labels, image_physical_pages=aligned_labels)
        raw = answer(*positional, **kwargs)
        _emit("qa_raw", raw_content=raw)
        return raw

    ra.query_llm_for_page_retrieval = retrieve_traced
    rs.convert_pdf_pages_to_base64_images = render_aligned
    rs.query_llm_with_images = answer_traced


def _patch_docmemo(ra, rs):
    from src.t021.response import postprocess_answer
    from agent.page_memory import PageMemory

    rs.parse_reasoning_response = postprocess_answer
    get_top_k = PageMemory.get_top_k
    retrieve = ra.retrieve_pages
    answer = rs.answer_from_pages

    def candidates_traced(memory, k, colqwen_scores=None):
        pages = get_top_k(memory, k, colqwen_scores)
        scores = colqwen_scores if colqwen_scores is not None else memory.colqwen_scores
        _emit("candidates", candidates=pages,
              colqwen_scores=[float(score) for score in scores],
              iteration=memory.iteration - 1,
              candidate_source="live_colqwen_cpu_with_original_page_memory")
        return pages

    def retrieve_traced(*args, **kwargs):
        summaries = kwargs.get("page_summaries", {})
        _emit("retrieval_input", question_used=kwargs.get("question"),
              candidates=[int(page) for page in summaries],
              document_structure=kwargs.get("doc_structure", ""))
        selected, summary = retrieve(*args, **kwargs)
        _emit("selected_pages", llm_selected_pages=selected, document_summary=summary)
        return selected, summary

    def answer_traced(*args, **kwargs):
        pages = list(kwargs.get("page_numbers", []))
        _emit("qa_input", question_used=kwargs.get("question"),
              pages_for_qa=pages, image_physical_pages=pages,
              image_dpi=kwargs.get("image_dpi"),
              page_text_lengths=[len(text) for text in kwargs.get("page_texts", [])])
        raw = answer(*args, **kwargs)
        _emit("qa_raw", raw_content=raw)
        return raw

    PageMemory.get_top_k = candidates_traced
    ra.retrieve_pages = retrieve_traced
    rs.answer_from_pages = answer_traced


def _args(method, base_url, model, max_tokens, seed):
    source = SOURCES[method]
    summaries = (source / "outputs/qwen35_9b/summaries" if method == "sd"
                 else ART / "mmlb/qwen35_9b/summaries")
    return SimpleNamespace(
        summaries_dir=str(summaries),
        data_base_path=str(ROOT / "data/MMLongBench/documents"),
        documents_dir=str(ROOT / "data/MMLongBench/documents"),
        embeddings_dir=str(ROOT / "data/MMLongBench/embeddings"),
        retrieval_model=model, qa_model=model,
        base_url_retrieval=base_url, base_url_qa=base_url,
        retrieval_base_url=base_url, qa_base_url=base_url,
        api_key="EMPTY", api_key_file=str(ART / "secrets/api_key"),
        retrieval_prompt_file=str(source / "prompts/page_retrieval_prompt.txt"),
        qa_prompt_file=str(source / "prompts/doc_qa_prompt.txt"),
        retrieval_prompt=str(source / "prompts/page_retrieval_prompt.txt"),
        qa_prompt=str(source / "prompts/doc_qa_prompt.txt"),
        max_tokens_retrieval=max_tokens, max_tokens_qa=max_tokens,
        max_rounds=3, max_iter=3, max_pages=10 if method == "sd" else 9,
        max_page_retrieval=30, image_dpi=150, extract_text=True, text_only=False,
        use_embedding_based_retrieval=True, retrieval_temperature=0.6,
        max_call_retries=3, cache_seed=None, seed=seed, embedding_device="cpu",
        query_top_pages_file=str(ROOT / "data/MMLongBench/query_top_pages/top_pages_k30_full.json"),
        use_maxsim_scores=False, force_top5_maxsim=False, maxsim_budget_replace=False,
    )


def run_one(sample, method, output_dir=None,
            base_url="http://127.0.0.1:8044/v1", *, model="docmemo-model",
            max_tokens=16384, sample_id=None, seed=0):
    """Run the original agent procedure for one full-identity sample.

    ``transport.install()`` and its ``record_sample`` context are owned by the
    caller, so every request (including retries) is recorded consistently with
    DocLens. This function does not write result files; ``output_dir`` is kept
    in the returned configuration for the caller's resumable journal.
    """
    global _EVENTS
    method = method.lower()
    if method not in SOURCES:
        raise ValueError(f"Unknown baseline method: {method}")
    if not _RUN_LOCK.acquire(blocking=False):
        raise RuntimeError("Baseline workers process one sample at a time")
    start = time.monotonic()
    try:
        ra, _rs, controller = _load(method)
        args = _args(method, base_url, model, max_tokens, seed)
        _EVENTS = []
        if method == "docmemo":
            import numpy as np

            np.random.seed(seed)
            embedding_model, processor = _cpu_embedding()
            manager = controller.create_groupchat(
                args, embedding_model, processor, _EMBEDDING_LOCK
            )
        elif method == "sd":
            import torch

            # Avoid upstream constructor's repeated GPU model initialization;
            # the original retrieval reply still computes and ranks all scores.
            args.use_embedding_based_retrieval = False
            manager = controller.create_groupchat(args)
            retriever = manager.groupchat.agents[0]
            retriever.model_emb, retriever.processor_emb = _cpu_embedding()
            retriever.device = torch.device("cpu")
            args.use_embedding_based_retrieval = True
        else:
            manager = controller.create_groupchat(args)
            retriever = manager.groupchat.agents[0]
            key = ra._query_cache_key(sample["doc_id"], sample["question"])
            if not retriever.query_top_pages_cache.get(key):
                raise RuntimeError("Missing SDP static embedding ranking; refusing full-summary fallback")

        manager.initiate_chat(
            message={"content": json.dumps(sample, ensure_ascii=False)},
            recipient=manager.groupchat.agents[0],
            cache=None,
        )
        messages = copy.deepcopy(manager.groupchat.messages)
        reasoning = [message for message in messages
                     if message.get("name") == "ReasoningAgent"]
        retrieval = [message for message in messages
                     if message.get("name") == "RetrieverAgent"]

        def decoded(message):
            content = message.get("content", "")
            if isinstance(content, dict):
                return content
            try:
                return json.loads(content)
            except (TypeError, ValueError):
                return {"unparsed_content": content}

        last_reasoning = decoded(reasoning[-1]) if reasoning else {}
        last_retrieval = decoded(retrieval[-1]) if retrieval else {}
        qa = [event for event in _EVENTS if event["event"] == "qa_raw"]
        from src.t021.response import extract_final

        final = extract_final(qa[-1].get("raw_content") or "") if qa else {
            "answer": "", "status": "no_qa_response", "response_type": "no_response"
        }
        qa_inputs = [event for event in _EVENTS if event["event"] == "qa_input"]
        return {
            "input": sample, "method": method, "sample_id": sample_id,
            "final_answer": final["answer"], "final_extraction": final,
            "final_answer_agent": last_reasoning.get("final_answer"),
            "response_type": last_reasoning.get("response_type", "no_response"),
            "relevant_pages": last_retrieval.get("relevant_pages", []),
            "pages_for_qa": qa_inputs[-1]["pages_for_qa"] if qa_inputs else [],
            "document_summary": last_retrieval.get("document_summary", ""),
            "chat_messages": messages, "reasoning_messages": reasoning,
            "retriever_messages": retrieval, "trace": _EVENTS,
            "seconds": time.monotonic() - start,
            "config": {**vars(args), "output_dir": str(output_dir) if output_dir else None,
                       "source": str(SOURCES[method]),
                       "source_commit": _module_commit(SOURCES[method]),
                       "generated_response_cache": False,
                       "native_thinking": False,
                       "embedding_placement": "CPU float32; one lazy encoder per worker",
                       "agent_round_semantics": "original max_round=3; not three QA cycles",
                       "adapter_repairs": ["final-only extraction",
                                           "SD/SDP physical image order matches selected labels"]},
        }
    finally:
        _EVENTS = None
        _RUN_LOCK.release()
