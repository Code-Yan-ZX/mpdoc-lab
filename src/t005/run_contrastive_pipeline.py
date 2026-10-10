"""T005 step 2: run the UNMODIFIED legacy SimpleDoc pipeline with contrastive summaries.

Byte-identical config to T002 R2 (run_R2.sh): same model, prompts, temperatures, retries,
candidate cache, page caps — the ONLY difference is which per-page summaries the retrieval
agent reads. Baseline arm = existing T002 full_R2 results (identical config, same code path).

Mechanism: for each sample we write a one-doc summaries dir holding the question-conditioned
contrastive rewrites for its candidate pages (originals elsewhere), then point the unmodified
RetrieverAgent at it by mutating args.summaries_dir before the chat. No shared pipeline file
is edited.

Result schema identical to run_simpledoc_chat.py: input / final_answer / relevant_pages /
document_summary.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from autogen import GroupChat, GroupChatManager
from agent.retriever_agent import RetrieverAgent
from agent.reasoning_agent import ReasoningAgent


def parse_arguments():
    p = argparse.ArgumentParser(description="T005 contrastive-summaries SimpleDoc run")
    p.add_argument("--input_file", default="data/MMLongBench/samples.json")
    p.add_argument("--output_file", default="research/results/T005/contrastive_results.json")
    p.add_argument("--contrastive_file", default="research/results/T005/contrastive_summaries.jsonl")
    p.add_argument("--baseline_summaries_dir", default="/home/yzx/doct/artifacts/mmlb/qwen35_9b/summaries")
    p.add_argument("--tmp_summaries_dir", default="research/results/T005/tmp_summaries")
    p.add_argument("--data_base_path", default="data/MMLongBench/documents")
    p.add_argument("--retrieval_model", default="docmemo-model")
    p.add_argument("--qa_model", default="docmemo-model")
    p.add_argument("--api_key_file", default="/home/yzx/doct/artifacts/secrets/api_key")
    p.add_argument("--base_url_retrieval", default="http://127.0.0.1:8000/v1")
    p.add_argument("--base_url_qa", default="http://127.0.0.1:8000/v1")
    p.add_argument("--retrieval_prompt_file", default="prompts/page_retrieval_prompt.txt")
    p.add_argument("--qa_prompt_file", default="prompts/doc_qa_prompt.txt")
    p.add_argument("--max_tokens_retrieval", type=int, default=4096)
    p.add_argument("--max_tokens_qa", type=int, default=2048)
    p.add_argument("--image_dpi", type=int, default=150)
    p.add_argument("--extract_text", action="store_true", default=True)
    p.add_argument("--text_only", action="store_true", default=False)
    p.add_argument("--max_iter", type=int, default=3)
    p.add_argument("--max_pages", type=int, default=9)
    p.add_argument("--max_page_retrieval", type=int, default=30)
    p.add_argument("--cache_seed", type=int, default=42)
    p.add_argument("--use_embedding_based_retrieval", action="store_true", default=True)
    p.add_argument("--query_top_pages_file", default="data/MMLongBench/query_top_pages/top_pages_k30_full.json")
    p.add_argument("--use_maxsim_scores", action="store_true", default=False)
    p.add_argument("--force_top5_maxsim", action="store_true", default=False)
    p.add_argument("--maxsim_budget_replace", action="store_true", default=False)
    p.add_argument("--colqwen_url", default="http://127.0.0.1:8001")
    p.add_argument("--retrieval_temperature", type=float, default=0.6)
    p.add_argument("--embeddings_dir", default="data/MMLongBench/embeddings")
    return p.parse_args()


def qkey(doc_id, question):
    return hashlib.sha1(f"{doc_id}\n{question}".encode("utf-8")).hexdigest()


def load_contrastive(path):
    store = {}
    with open(path) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("ok") and rec.get("pages"):
                store[rec["key"]] = rec["pages"]
    return store


def write_tmp_summaries(tmp_dir, doc_id, baseline_dir, contrast_pages, candidates):
    """One-file summaries dir for this sample: candidates -> contrastive, others -> baseline."""
    os.makedirs(tmp_dir, exist_ok=True)
    dst = os.path.join(tmp_dir, f"{doc_id}.json")
    if os.path.exists(dst):
        os.remove(dst)
    src = os.path.join(baseline_dir, f"{doc_id}.json")
    if os.path.exists(src):
        shutil.copyfile(src, dst)
        data = json.load(open(dst))
    else:
        data = {"doc_id": doc_id, "pages": {}}
    pages = data.setdefault("pages", {})
    cand_set = {str(int(c)) for c in (candidates or [])}
    for k in list(pages.keys()):
        if k in cand_set:
            del pages[k]
    for k, v in (contrast_pages or {}).items():
        pages[k] = {"summary": v}
    with open(dst, "w") as f:
        json.dump(data, f, ensure_ascii=False)
    return dst


def main():
    args = parse_arguments()
    args = SimpleNamespace(**vars(args))

    samples = json.load(open(args.input_file))
    store = load_contrastive(args.contrastive_file)
    cache = json.load(open(args.query_top_pages_file))["entries"]

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)
    if os.path.exists(args.output_file):
        all_results = json.load(open(args.output_file))
        processed = {json.dumps(r["input"], sort_keys=True) for r in all_results}
        print(f"Loaded {len(all_results)} previously processed results.")
    else:
        all_results, processed = [], set()

    retriever = RetrieverAgent(args)
    reasoner = ReasoningAgent(args)

    def _custom_selector(last, groupchat):
        if last is None:
            return retriever
        return reasoner if last == retriever else retriever

    n_treated = n_fallback = 0
    for sample in samples:
        sample_key = json.dumps(sample, sort_keys=True)
        if sample_key in processed:
            continue
        doc_id, question = sample["doc_id"], sample["question"]
        key = qkey(doc_id, question)
        entry = cache.get(key)
        candidates = [int(p) for p in entry.get("top_pages", [])[:30]] if entry else []
        cpages = store.get(key)
        if cpages:
            write_tmp_summaries(args.tmp_summaries_dir, doc_id, args.baseline_summaries_dir,
                                cpages, candidates)
            n_treated += 1
        else:
            # no contrastive rewrite (gen failure / no cache): fall back to baseline dir
            args.summaries_dir = args.baseline_summaries_dir
            n_fallback += 1
        if cpages:
            args.summaries_dir = args.tmp_summaries_dir

        groupchat = GroupChat(agents=[retriever, reasoner], messages=[], max_round=args.max_iter)
        groupchat.select_speaker = _custom_selector
        manager = GroupChatManager(groupchat=groupchat, llm_config=False)
        chat_result = manager.initiate_chat(message={"content": json.dumps(sample)}, recipient=retriever)

        reasoning_reply, retriever_output = None, None
        for msg in reversed(chat_result.chat_history):
            if msg.get("name", "") == "ReasoningAgent" and reasoning_reply is None:
                reasoning_reply = msg["content"]
            elif msg.get("name", "") == "RetrieverAgent" and retriever_output is None:
                try:
                    retriever_output = json.loads(msg["content"])
                except Exception:
                    retriever_output = {}
            if reasoning_reply and retriever_output:
                break

        try:
            parsed = json.loads(reasoning_reply)
            final_answer_clean = parsed.get("final_answer", reasoning_reply)
        except Exception:
            final_answer_clean = reasoning_reply

        all_results.append({
            "input": sample,
            "final_answer": final_answer_clean,
            "relevant_pages": retriever_output.get("relevant_pages", []),
            "document_summary": retriever_output.get("document_summary", ""),
            "t005_meta": {"contrastive": bool(cpages), "key": key},
        })
        with open(args.output_file, "w") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)

    print(f"All results saved to {args.output_file} (treated={n_treated} fallback={n_fallback})")


if __name__ == "__main__":
    main()
