"""Trace instrumentation for DocMemo runs (T002).

Thin monkey-patch wrapper around the upstream DocMemo clone at
$ARTIFACT_ROOT/DocMemo. No upstream file is modified; all patches are
installed by :func:`install_patches` and write per-sample / per-round records
to a jsonl sidecar.

Trace record (one json object per line):
  {sample_id, doc_id, round, question_used, candidates, colqwen_scores,
   llm_selected_pages, pages_for_qa, useful_pages, irrelevant_pages,
   response_type, final_answer}

Fields are filled as they become available within a round:
- PageMemory.get_top_k  -> round, colqwen_scores, candidates
- retrieve_pages        -> question_used, llm_selected_pages
- retriever reply       -> pages_for_qa
- reasoning reply       -> final_answer, response_type, useful/irrelevant_pages
"""

import json
import threading


class _State(threading.local):
    sample_id = None
    doc_id = None


_state = _State()
_lock = threading.Lock()
_trace_path = None


def set_current_sample(sample_id, doc_id):
    _state.sample_id = sample_id
    _state.doc_id = doc_id


def init_trace(path):
    global _trace_path
    _trace_path = str(path)
    with open(_trace_path, "a", encoding="utf-8"):
        pass


def emit(**fields):
    if _trace_path is None:
        return
    record = {"sample_id": _state.sample_id, "doc_id": _state.doc_id}
    record.update({k: v for k, v in fields.items() if v is not None})
    with _lock:
        with open(_trace_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def install_patches(upstream_root):
    """Import upstream modules and wrap the trace points."""
    import sys
    sys.path.insert(0, str(upstream_root))

    import numpy as np
    from agent.page_memory import PageMemory
    import agent.retriever_agent as _ra
    import agent.reasoning_agent as _rsn
    import modules.page_retrieval as _pr

    # -- PageMemory.get_top_k: round + colqwen scores + Thompson candidates ----
    _orig_get_top_k = PageMemory.get_top_k

    def _traced_get_top_k(self, k, colqwen_scores=None):
        result = _orig_get_top_k(self, k, colqwen_scores)
        emit(
            round=self.iteration - 1,
            colqwen_scores=(np.asarray(colqwen_scores if colqwen_scores is not None
                                       else self.colqwen_scores, dtype=float)
                            .round(6).tolist()),
            candidates=result,
        )
        return result

    PageMemory.get_top_k = _traced_get_top_k

    # -- retrieve_pages: question used + LLM page selection -------------------
    _orig_retrieve_pages = _pr.retrieve_pages

    def _traced_retrieve_pages(*args, **kwargs):
        selected, query_summary = _orig_retrieve_pages(*args, **kwargs)
        emit(
            question_used=kwargs.get("question", args[0] if args else None),
            llm_selected_pages=selected,
        )
        return selected, query_summary

    _pr.retrieve_pages = _traced_retrieve_pages

    # -- retriever reply: pages_for_qa (relevant_pages in the reply) ----------
    _orig_ra_reply = _ra._generate_reply

    def _traced_ra_reply(agent, messages, sender, config):
        ok, content = _orig_ra_reply(agent, messages, sender, config)
        try:
            data = json.loads(content)
            emit(pages_for_qa=data.get("relevant_pages", []))
        except Exception:
            pass
        return ok, content

    _ra._generate_reply = _traced_ra_reply

    # -- reasoning reply: final answer + memory feedback -----------------------
    _orig_rsn_reply = _rsn._generate_reply

    def _traced_rsn_reply(agent, messages, sender, config):
        ok, content = _orig_rsn_reply(agent, messages, sender, config)
        try:
            data = json.loads(content)
            emit(
                final_answer=data.get("final_answer"),
                response_type=data.get("response_type"),
                useful_pages=data.get("useful_pages", []),
                irrelevant_pages=data.get("irrelevant_pages", []),
            )
        except Exception:
            pass
        return ok, content

    _rsn._generate_reply = _traced_rsn_reply
