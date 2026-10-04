#!/usr/bin/env python3
"""Traced DocMemo runner (T002 R1/R3).

Thin wrapper around the upstream DocMemo clone: same CLI as
`pipeline/run_docmemo.py` plus `--seed` and `--trace-file`. Reimplements only
the outer sample loop (resumability, thread pool, seeding, trace keys); all
agent logic is imported from the upstream clone and instrumented via
`docmemo_trace.install_patches` (no upstream file is modified).

DEVIATION (per T002 spec): `np.random.seed(<seed>)` is set at the start of each
sample so the unseeded Thompson sampling in PageMemory becomes reproducible.
With `--n-jobs > 1` the global numpy RNG is shared across worker threads, so
exact reproducibility holds only for single-threaded runs; R1/R3 therefore
should run with `--n-jobs 1` (seeded) or accept thread interleaving noise.
"""

import argparse
import json
import sys
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from types import SimpleNamespace

import numpy as np  # used inside process() to seed Thompson sampling
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT))

UPSTREAM = Path("/home/yzx/doct/artifacts/DocMemo")

import docmemo_trace  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Traced DocMemo runner")
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--documents-dir", required=True)
    parser.add_argument("--embeddings-dir", required=True)
    parser.add_argument("--summaries-dir", required=True)
    parser.add_argument("--output-file", required=True)
    parser.add_argument("--trace-file", required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--colqwen-model", default=str(
        Path("/home/yzx/doct/artifacts/models/colqwen2.5-v0.2")))
    parser.add_argument("--embedding-device", default="cpu")
    parser.add_argument("--retrieval-model", required=True)
    parser.add_argument("--qa-model", required=True)
    parser.add_argument("--retrieval-base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--qa-base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--retrieval-prompt", default=str(
        Path("/home/yzx/doct/artifacts/DocMemo/prompts/page_retrieval_prompt.txt")))
    parser.add_argument("--qa-prompt", default=str(
        Path("/home/yzx/doct/artifacts/DocMemo/prompts/doc_qa_prompt.txt")))
    parser.add_argument("--max-tokens-retrieval", type=int, default=8192)
    parser.add_argument("--max-tokens-qa", type=int, default=2048)
    parser.add_argument("--image-dpi", type=int, default=150)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--max-pages", type=int, default=9)
    parser.add_argument("--max-page-retrieval", type=int, default=30)
    parser.add_argument("--n-jobs", type=int, default=2)
    return parser.parse_args()


def main():
    args = SimpleNamespace(**vars(parse_args()))

    docmemo_trace.install_patches(UPSTREAM)
    docmemo_trace.init_trace(args.trace_file)

    sys.path.insert(0, str(UPSTREAM))
    from utils.api import resolve_api_key
    from pipeline.groupchat_controller import create_groupchat
    from colpali_engine.models import ColQwen2_5, ColQwen2_5_Processor

    args.api_key = resolve_api_key(args.api_key)
    output_path = Path(args.output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    samples = json.loads(Path(args.input_file).read_text(encoding="utf-8"))
    results = json.loads(output_path.read_text(encoding="utf-8")) if output_path.exists() else []
    processed = {json.dumps(r["input"], sort_keys=True) for r in results}

    device = torch.device(args.embedding_device)
    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16
    processor = ColQwen2_5_Processor.from_pretrained(args.colqwen_model)
    model = ColQwen2_5.from_pretrained(
        args.colqwen_model, torch_dtype=dtype, trust_remote_code=True,
    ).to(device).eval()
    embedding_lock = threading.Lock()
    output_lock = threading.Lock()

    def process(sample):
        try:
            np.random.seed(args.seed)  # DEVIATION: seed Thompson sampling per sample
            docmemo_trace.set_current_sample(
                sample.get("doc_id") or "", sample.get("doc_id"))
            manager = create_groupchat(args, model, processor, embedding_lock)
            manager.initiate_chat(
                recipient=manager.groupchat.agents[0],
                message={"content": json.dumps(sample)},
            )
            messages = manager.groupchat.messages
            reasoning = next(
                (m.get("content", "") for m in reversed(messages)
                 if m.get("name") == "ReasoningAgent"), "")
            retrieval = next(
                (m.get("content", "{}") for m in reversed(messages)
                 if m.get("name") == "RetrieverAgent"), "{}")
            reasoning_data = json.loads(reasoning) if reasoning else {}
            retrieval_data = json.loads(retrieval)
            answer = reasoning_data.get("final_answer")
            return {
                "input": sample,
                "final_answer": answer if isinstance(answer, str) else None,
                "relevant_pages": retrieval_data.get("relevant_pages", []),
                "document_summary": retrieval_data.get("document_summary", ""),
            }
        except Exception as error:  # noqa: BLE001
            traceback.print_exc()
            return {"input": sample, "final_answer": None, "relevant_pages": [],
                    "document_summary": "", "error": str(error)}

    pending = [s for s in samples
               if json.dumps(s, sort_keys=True) not in processed]
    with ThreadPoolExecutor(max_workers=args.n_jobs) as executor:
        futures = [executor.submit(process, s) for s in pending]
        for future in as_completed(futures):
            result = future.result()
            with output_lock:
                results.append(result)
                output_path.write_text(
                    json.dumps(results, ensure_ascii=False, indent=1),
                    encoding="utf-8")
    print(f"TRACED_RUN_DONE {output_path} ({len(results)}/{len(samples)})")


if __name__ == "__main__":
    main()
