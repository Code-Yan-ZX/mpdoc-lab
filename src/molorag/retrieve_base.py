"""T008 - MoLoRAG reproduction, Step 2a: base retriever (M3DocRAG arm).

Verbatim from VLMRetriever/retrieve.py::base_retrieve: ColPali query-vs-page
multi-vector scores, top-20 ranking (1-indexed). Sharded + resumable jsonl.
"""
import os
import sys
import json
import argparse
import torch
from tqdm import tqdm
from colpali_engine.models import ColPali, ColPaliProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retrieve_core import load_all_doc_embeddings, load_samples, EMB_DIR, patch_colpali_adapter

COLPALI_PATH = "/home/yzx/doct/artifacts/models/colpali"
OUT_DIR = "/home/yzx/doct/mpdoc-lab/research/results/T008/retrieved"


def compute_scores(processor, encoder, device, query, all_embeds, batch_size=512):
    queries = processor.process_queries(queries=[query]).to(device)
    query_embeds = encoder(**queries)
    all_scores = []
    for idx in range(0, all_embeds.shape[0], batch_size):
        batch_embeds = all_embeds[idx: idx + batch_size]
        batch_embeds = torch.FloatTensor(batch_embeds).to(device=device, dtype=query_embeds.dtype)
        with torch.no_grad():
            tmp_scores = processor.score_multi_vector(query_embeds, batch_embeds)
            if len(tmp_scores.shape) > 1:
                tmp_scores = tmp_scores[0]
        all_scores.append(tmp_scores)
    scores = torch.cat(all_scores, dim=0).cpu()
    del all_scores, queries, query_embeds
    return scores


def key_of(sample):
    return f"{sample['doc_id']}||{sample['question']}"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n_shards", type=int, default=1)
    parser.add_argument("--out_name", type=str, default="base")
    parser.add_argument("--limit", type=int, default=0, help="smoke: only first N of this shard")
    args = parser.parse_args()

    device = torch.device(args.device)
    doc2emb = load_all_doc_embeddings(EMB_DIR)
    patch_colpali_adapter()
    model = ColPali.from_pretrained(COLPALI_PATH, torch_dtype=torch.bfloat16, device_map=device).eval()
    processor = ColPaliProcessor.from_pretrained(COLPALI_PATH)

    samples = load_samples()
    my = [s for i, s in enumerate(samples) if i % args.n_shards == args.shard]
    if args.limit:
        my = my[:args.limit]
    out_path = f"{OUT_DIR}/{args.out_name}_shard{args.shard}.jsonl"
    os.makedirs(OUT_DIR, exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                done.add(key_of(json.loads(line)))
            except Exception:
                pass
    print(f"shard {args.shard}/{args.n_shards}: {len(my)} samples, done {len(done)}", flush=True)

    with open(out_path, "a") as fout:
        for sample in tqdm(my, desc=f"base shard{args.shard}"):
            if key_of(sample) in done:
                continue
            query = sample["question"]
            target_doc = sample["doc_id"].replace(".pdf", "")
            target_doc_embedding = doc2emb[target_doc]
            scores = compute_scores(processor, model, device, query, target_doc_embedding)
            top_indices = scores.argsort(dim=-1, descending=True)[:args.top_k].tolist()
            top_scores = scores[top_indices].tolist()
            # 1-indexed (verbatim comment)
            ranked_pages = [idx + 1 for idx in top_indices]
            row = {"doc_id": sample["doc_id"], "question": sample["question"],
                   "method": "base", "top_k": args.top_k,
                   "pages_ranking": ranked_pages, "pages_scores": top_scores}
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            fout.flush()
