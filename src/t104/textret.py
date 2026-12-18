"""Lexical (BM25) page retrieval over PyMuPDF text, per document."""
import json, math, re, collections
from pathlib import Path

PAGES = Path("research/results/T104/page_text.jsonl")
STOP = set("the a an of in on for to and or is are was were what which how many much according report document page table figure does did with from by as at be this that these those it its their there here about you your answer question please".split())


def tok(s):
    return [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-]{1,}|\d+(?:[.,]\d+)*", s)]


def load():
    docs = collections.defaultdict(dict)
    for line in PAGES.open():
        r = json.loads(line)
        docs[r["doc_id"]][r["page"]] = tok(r["text"])
    return docs


def bm25_rank(query, pages, k1=1.2, b=0.75):
    q = [t for t in tok(query) if t not in STOP]
    if not q:
        return sorted(pages)
    keys = sorted(pages)
    n = len(keys)
    avgdl = sum(len(pages[p]) for p in keys) / n
    df = collections.Counter()
    for p in keys:
        present = set(pages[p])
        for t in q:
            if t in present:
                df[t] += 1
    scores = {}
    for p in keys:
        toks = pages[p]
        tf = collections.Counter(toks)
        dl = len(toks)
        s = 0.0
        for t in q:
            if tf[t] == 0:
                continue
            idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
            s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * dl / avgdl))
        scores[p] = s
    return sorted(keys, key=lambda p: (-scores[p], p))


if __name__ == "__main__":
    docs = load()
    rows = []
    for s in json.load(open("data/MMLongBench/samples.json")):
        n = max(docs[s["doc_id"]])
        gold = [p for p in (s.get("evidence_pages") or []) if 1 <= p <= n]
        if not gold:
            continue
        rank = bm25_rank(s["question"], docs[s["doc_id"]])
        rows.append({"doc_id": s["doc_id"], "question": s["question"], "gold": gold, "rank": rank})
    Path("research/results/T104/bm25_ranking.json").write_text(json.dumps(rows))
    print("wrote", len(rows))
