"""T008 - MoLoRAG reproduction, Step 2b: beam-search retriever (MoLoRAG / MoLoRAG* arms).

Verbatim from VLMRetriever/retrieve.py::vlm_retrieve (+ DocumentRetriever.compute_scores).
Only deviation: the 1-5 relevance VLM is a vLLM endpoint (ScorerVLM), and workers thread
over samples within a shard (per-sample beam search itself is sequential, as in official).

Official MMLong hyperparams (retrieve.py defaults + repo comments):
  alpha=0.4, beam_width=3, max_hop=4, graph k=5 / threshold=0.8 cosine,
  score threshold 0.3 (QwenVL-3B base) / 0.4 (QwenVL-3B-lora)
"""
import os
import sys
import json
import argparse
import torch
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
from colpali_engine.models import ColPali, ColPaliProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from retrieve_core import (load_all_doc_embeddings, load_samples, get_graph,
                           ScorerVLM, EMB_DIR, patch_colpali_adapter)
from retrieve_base import compute_scores, key_of

COLPALI_PATH = "/home/yzx/doct/artifacts/models/colpali"
OUT_DIR = "/home/yzx/doct/mpdoc-lab/research/results/T008/retrieved"

ARGS = None  # populated in main


def vlm_retrieve(scorer, processor, encoder, device, query, all_embeds, graph, doc_id,
                 alpha, beam_width, max_hop, threshold, verbose=True):
    """verbatim from retrieve.py::DocumentRetriever.vlm_retrieve"""
    scores = compute_scores(processor, encoder, device, query, all_embeds)
    min_score = torch.min(scores).item()
    max_score = torch.max(scores).item()
    score_range = max_score - min_score if max_score > min_score else 1.0

    vlm_score_cache, vlm_query_times = {}, 0
    score_dict = {i: (scores[i].item() - min_score) / score_range for i in range(scores.shape[0])}

    # Initialize the beam search
    beam = scores.argsort(dim=-1, descending=True)[:beam_width].tolist()
    visited = set(beam)

    for node in beam:
        vlm_score = scorer.query_vlm_relevance(query, (doc_id, node + 1))
        vlm_query_times += 1
        vlm_score_cache[node] = vlm_score
        norm_vlm_score = (vlm_score - 1.0) / 4.0
        combined_score = alpha * score_dict[node] + (1.0 - alpha) * norm_vlm_score
        score_dict[node] = combined_score

    if verbose:
        print(f"Initial Beam: {[node_id + 1 for node_id in beam]}; "
              f"Scores: {[round(score_dict[node], 3) for node in beam]}", flush=True)

    result_dict = {node: score_dict[node] for node in beam}

    # Start the beam search
    for hop in range(max_hop):
        candidates = []
        for node in beam:
            candidate_neighbors = graph.get(node, []) if graph else []
            for neighbor in candidate_neighbors:
                if neighbor not in visited:
                    visited.add(neighbor)
                    sim_score = score_dict[neighbor]
                    vlm_score = scorer.query_vlm_relevance(query, (doc_id, neighbor + 1))
                    vlm_query_times += 1
                    vlm_score_cache[neighbor] = vlm_score
                    norm_vlm_score = (vlm_score - 1.0) / 4.0
                    combined_score = alpha * sim_score + (1.0 - alpha) * norm_vlm_score
                    score_dict[neighbor] = combined_score
                    candidates.append((neighbor, combined_score))
                    result_dict[neighbor] = combined_score

        if not candidates:
            break

        candidates = sorted(candidates, key=lambda x: x[1], reverse=True)[:beam_width]
        beam = [node for node, _ in candidates]
        if verbose:
            print(f"Hop {hop + 1} Beam: {[n + 1 for n in beam]}", flush=True)

    final_results = [(node, score) for node, score in result_dict.items() if score >= threshold]
    final_results = sorted(final_results, key=lambda x: x[1], reverse=True)
    evidence_pages = [node + 1 for node, _ in final_results]
    page_scores = [score for _, score in final_results]
    torch.cuda.empty_cache()

    print(f"Total Pages {all_embeds.shape[0]}; VLM Query Times: {vlm_query_times}", flush=True)
    return evidence_pages, page_scores


def process_one(sample, scorer, processor, encoder, device, pargs):
    query = sample["question"]
    target_doc = sample["doc_id"].replace(".pdf", "")
    target_doc_embedding = load_doc_emb(target_doc)
    target_graph = _graph_cache.get(target_doc)
    if target_graph is None:
        target_graph = {}
    ranked_pages, page_scores = vlm_retrieve(
        scorer, processor, encoder, device, query, target_doc_embedding, target_graph, target_doc,
        alpha=pargs.alpha, beam_width=pargs.beam_width, max_hop=pargs.max_hop,
        threshold=pargs.threshold, verbose=pargs.beam_verbose)
    return {"doc_id": sample["doc_id"], "question": sample["question"],
            "method": pargs.method_name, "model_name": pargs.model_name,
            "alpha": pargs.alpha, "beam_width": pargs.beam_width, "max_hop": pargs.max_hop,
            "threshold": pargs.threshold,
            "pages_ranking": ranked_pages, "pages_scores": page_scores}


from threading import Lock
_emb_cache, _graph_cache = {}, {}
_lock = Lock()


def load_doc_emb(doc_id):
    with _lock:
        if doc_id not in _emb_cache:
            _emb_cache[doc_id] = torch.load(f"{EMB_DIR}/{doc_id}.pt", map_location="cpu",
                                            weights_only=True).detach().numpy()
        return _emb_cache[doc_id]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--method_name", type=str, choices=["beamsearch", "beamsearch_LoRA"])
    parser.add_argument("--model_name", type=str, choices=["QwenVL-3B", "QwenVL-3B-lora"])
    parser.add_argument("--scorer_base_url", type=str, default="http://127.0.0.1:8010/v1")
    parser.add_argument("--threshold", type=float, default=0.3)  # 0.4 for MMLong + QwenVL-3B-lora
    parser.add_argument("--alpha", type=float, default=0.4)
    parser.add_argument("--beam_width", type=int, default=3)
    parser.add_argument("--max_hop", type=int, default=4)
    parser.add_argument("--beam_verbose", action="store_true")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--n_shards", type=int, default=1)
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="smoke: only first N of this shard")
    pargs = parser.parse_args()

    device = torch.device(pargs.device)
    patch_colpali_adapter()
    model = ColPali.from_pretrained(COLPALI_PATH, torch_dtype=torch.bfloat16, device_map=device).eval()
    processor = ColPaliProcessor.from_pretrained(COLPALI_PATH)
    scorer = ScorerVLM(base_url=pargs.scorer_base_url)

    samples = load_samples()
    my = [s for i, s in enumerate(samples) if i % pargs.n_shards == pargs.shard]
    if pargs.limit:
        my = my[:pargs.limit]
    out_path = f"{OUT_DIR}/{pargs.method_name}_shard{pargs.shard}.jsonl"
    os.makedirs(OUT_DIR, exist_ok=True)
    done = set()
    if os.path.exists(out_path):
        for line in open(out_path):
            try:
                done.add(key_of(json.loads(line)))
            except Exception:
                pass
    todo = [s for s in my if key_of(s) not in done]
    print(f"{pargs.method_name} shard {pargs.shard}/{pargs.n_shards}: "
          f"{len(my)} samples, todo {len(todo)}", flush=True)

    # preload graphs for this shard's docs (disk cache, CPU)
    docs = sorted(set(s["doc_id"].replace(".pdf", "") for s in my))
    for d in tqdm(docs, desc=f"graphs shard{pargs.shard}"):
        g = get_graph(d, threshold=0.8, k_value=5, sim_measure="cosine")
        _graph_cache[d] = g if g is not None else {}

    fout_lock = Lock()
    with open(out_path, "a") as fout:
        def work(sample):
            row = process_one(sample, scorer, processor, model, device, pargs)
            with fout_lock:
                fout.write(json.dumps(row, ensure_ascii=False) + "\n")
                fout.flush()
            return row

        with ThreadPoolExecutor(max_workers=pargs.threads) as ex:
            list(tqdm(ex.map(work, todo), total=len(todo), desc=f"{pargs.method_name} s{pargs.shard}"))
