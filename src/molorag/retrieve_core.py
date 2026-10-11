"""T008 - MoLoRAG reproduction, shared retrieval core.

Score-computation / base-retrieve / vlm-retrieve logic copied VERBATIM from
MoLoRAG VLMRetriever/retrieve.py + utils/datautil.py (only renamed args -> explicit
params, and the VLM relevance scorer is an OpenAI-compatible vLLM endpoint instead of
an in-process transformers model - same weights, same sampling params).
"""
import os
import re
import json
import base64
import numpy as np
from collections import defaultdict
from openai import OpenAI

REPO = "/home/yzx/doct/mpdoc-lab"
ART = "/home/yzx/doct/artifacts/molorag"
IMG_DIR = f"{ART}/tmp_imgs"
EMB_DIR = f"{ART}/tmp_embs/MMLong"
GRAPH_DIR = f"{ART}/graphs/MMLong"
DOC_DIR = f"{REPO}/data/MMLongBench/documents"
COLPALI_PATH = "/home/yzx/doct/artifacts/models/colpali"
COLPALI_BASE = "/home/yzx/doct/artifacts/models/colpaligemma-base"


def patch_colpali_adapter():
    """vidore/colpali is a LoRA adapter over vidore/colpaligemma-3b-mix-448-base; point the
    local adapter_config.json at the local base snapshot (same trick T001 used for colqwen2.5).
    Idempotent; call once before ColPali.from_pretrained."""
    import json as _json
    ac_path = f"{COLPALI_PATH}/adapter_config.json"
    ac = _json.load(open(ac_path))
    if ac.get("base_model_name_or_path") != COLPALI_BASE:
        ac["base_model_name_or_path"] = COLPALI_BASE
        _json.dump(ac, open(ac_path, "w"), indent=2)

# verbatim from VLMRetriever/data_collection.py::generate_relevance_prompt (MMLong branch)
def generate_relevance_prompt(cur_query: str):
    prompt = """# GOAL #\nYou are an Retrieval Expert, and your task is to evaluate how relevant the input document page is to the given query.""" \
             """Rate the relevance on a scale of 1 to 5, where:\n""" \
             """- 5: Highly relevant - contains complete information needed to answer the query\n""" \
             """- 4: Very relevant - contains most of the information needed\n""" \
             """- 3: Moderately relevant - contains some useful information\n""" \
             """- 2: Slightly relevant - has minor connection to the query\n""" \
             """- 1: Irrelevant - contains no information related to the query\n""" \
             """# INSTRUCTION #\nPlease first read the given query, think about what knowledge is required to answer that query, and then carefully go through the document snapshot for judgment.\n""" \
             """# QUERY #\n""" + cur_query + "\nPlease generate just a single number (1-5) representing your relevance judgment. Your answer should be a single number without any extra contents. \n"
    return prompt


def load_all_doc_embeddings(root_dir):
    """verbatim from utils/datautil.py"""
    import torch
    emb_files = sorted(f for f in os.listdir(root_dir) if f.endswith(".pt"))
    docid2emb = {}
    for emb_file in emb_files:
        embeds = torch.load(f"{root_dir}/{emb_file}", map_location="cpu",
                            weights_only=True).detach().numpy()
        doc_id = emb_file.replace(".pt", "")
        docid2emb[doc_id] = embeds
    return docid2emb


def cosine_similarity(vec1, vec2):
    return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))


def similarity_func(vec1, vec2, metric="cosine"):
    assert metric in ["cosine", "distance"]
    return cosine_similarity(vec1, vec2)


def compute_embed_similarity(doc1_embed, doc2_embed, sim_func="distance"):
    doc1_avg = np.mean(doc1_embed, axis=0)
    doc2_avg = np.mean(doc2_embed, axis=0)
    return similarity_func(doc1_avg, doc2_avg, sim_func)


def construct_page_graph(doc_emb, threshold=0.7, k_value=5, sim_measure="cosine"):
    """verbatim from utils/datautil.py"""
    n_pages, _, _ = doc_emb.shape
    if n_pages <= 3:
        return None

    edges = []
    sim_matrix = np.zeros((n_pages, n_pages))
    for i in range(n_pages):
        for j in range(i + 1, n_pages):
            sim_score = compute_embed_similarity(doc_emb[i], doc_emb[j], sim_func=sim_measure)
            sim_matrix[i][j] = sim_score
            sim_matrix[j][i] = sim_score

    for i in range(n_pages):
        sim_scores = sim_matrix[i]
        top_k_indices = np.argsort(sim_scores)[::-1][:k_value]
        for j in top_k_indices:
            if sim_scores[j] >= threshold:
                edges.append((i, j))

    page_graph_dict = defaultdict(list)
    for u, v in edges:
        page_graph_dict[int(u)].append(int(v))
        page_graph_dict[int(v)].append(int(u))
    page_graph_dict = {k: list(set(v)) for k, v in page_graph_dict.items()}
    return page_graph_dict


def get_graph(doc_id, threshold=0.8, k_value=5, sim_measure="cosine"):
    """construct_page_graph with a per-doc disk cache (pure speed, identical output).
    Concurrent-safe: atomic tmp+rename writes; corrupted/partial cache files are
    recomputed instead of crashing the shard."""
    cache = f"{GRAPH_DIR}/{doc_id}.json"
    if os.path.exists(cache):
        try:
            g = json.load(open(cache))
            return {int(k): v for k, v in g.items()} if g else None
        except Exception:
            pass  # partial/corrupt cache from a concurrent write - recompute below
    import torch
    doc_emb = torch.load(f"{EMB_DIR}/{doc_id}.pt", map_location="cpu",
                         weights_only=True).detach().numpy()
    g = construct_page_graph(doc_emb, threshold=threshold, k_value=k_value,
                             sim_measure=sim_measure)
    os.makedirs(GRAPH_DIR, exist_ok=True)
    tmp = f"{cache}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(g if g is not None else {}, f)
    os.replace(tmp, cache)
    return g


def encode_image_to_base64(img_path):
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


class ScorerVLM:
    """Qwen2.5-VL-3B scorer served by vLLM (OpenAI API). Same weights/sampling as the
    official in-process get_response_concat(max_new_tokens=16, temperature=1)."""

    def __init__(self, base_url, api_key="EMPTY", max_new_tokens=16, temperature=1.0):
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=180, max_retries=2)
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature

    def query_vlm_relevance(self, query, doc_info, dataset="MMLong"):
        """verbatim logic from retrieve.py::query_vlm_relevance"""
        doc_id, page_num = doc_info
        img_path = f"{IMG_DIR}/{dataset}/{doc_id}-{page_num}.png"
        prompt = generate_relevance_prompt(query) if dataset == "MMLong" else None
        try:
            response = self._get_response_concat(prompt, img_path)
            score_match = re.search(r'[1-5]', response)
            relevance_score = int(score_match.group(0)) if score_match else 3
        except Exception as e:
            print(f"Error in VLM for {doc_id}-{page_num}; Exception {e}", flush=True)
            relevance_score = 1
        return relevance_score

    def _get_response_concat(self, prompt, img_path):
        url = f"data:image/png;base64,{encode_image_to_base64(img_path)}"
        resp = self.client.chat.completions.create(
            model="docmemo-model",
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": prompt},
            ]}],
            max_tokens=self.max_new_tokens,
            temperature=self.temperature,
        )
        return resp.choices[0].message.content.strip()


def load_samples():
    return json.load(open(f"{REPO}/data/MMLongBench/samples.json"))
