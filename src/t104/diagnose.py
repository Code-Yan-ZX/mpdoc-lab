"""T104 diagnostic: coverage gap and structural localizability of missing evidence.

Uses frozen T008 ColPali rankings (no new retrieval) and PyMuPDF page text.
Offline, judge-free. Evaluates page-acquisition strategies at equal budget.
"""
import json, re, glob, collections, statistics
from pathlib import Path

SAMPLES = Path("data/MMLongBench/samples.json")
T008 = Path("research/results/T008/retrieved/base_shard0.jsonl")
PAGES = Path("research/results/T104/page_text.jsonl")
OUT = Path("research/results/T104/diagnostic.json")

CAP = re.compile(r"\b(Table|TABLE|Figure|FIGURE|Fig\.|Chart|Exhibit|Appendix|Section|Sec\.)\s*([A-Z]?\d+(?:\.\d+)?)", re.I)
PAGEREF = re.compile(r"\b(?:page|p\.|pp\.)\s*(\d+)", re.I)
CONT = re.compile(r"\b(continued|cont\.|continued from|cont'd)\b", re.I)


def load_pages():
    pages = {}
    for line in PAGES.open():
        r = json.loads(line)
        pages.setdefault(r["doc_id"], {})[r["page"]] = r
    return pages


def norm_tokens(s):
    return [w.lower() for w in re.findall(r"[A-Za-z][A-Za-z\-]{2,}", s)]


def key_terms(q):
    stop = set("the a an of in on for to and or is are was were what which how many much according report document page table figure does did with from by as at be this that these those it its their there here about".split())
    return [t for t in set(norm_tokens(q)) if t not in stop and len(t) > 3]


def section_heads(text):
    """Very rough headings: short title-case-ish lines."""
    heads = []
    for line in text.splitlines():
        s = line.strip()
        if 3 <= len(s) <= 80 and len(s.split()) <= 10 and not s.endswith(('.', ',', ';', ':')):
            if sum(c.isupper() for c in s) >= max(1, len(s) // 8) or s[0].isupper():
                heads.append(s.lower())
    return set(heads)


def main():
    samples = json.load(open(SAMPLES))
    base = {(r["doc_id"], r["question"]): r for r in map(json.loads, T008.open())}
    pages = load_pages()

    rows = []
    for s in samples:
        n_pages = max(pages[s["doc_id"]].keys())
        gold = [int(p) for p in (s.get("evidence_pages") or [])]
        gold = [p for p in gold if 1 <= p <= n_pages]
        if not gold:
            continue
        r = base.get((s["doc_id"], s["question"]))
        if r is None:
            continue
        ranking = r["pages_ranking"]
        obs = ranking[:3]
        read = list(obs)
        gold_set = set(gold)

        def metrics(readset):
            rs = set(readset)
            hit = len(gold_set & rs)
            return {
                "coverage": gold_set.issubset(rs),
                "recall": hit / len(gold_set),
                "n_read": len(rs),
            }

        m = {"id": f'{s["doc_id"]}::{s["question"]}', "doc_id": s["doc_id"],
             "question": s["question"], "gold": gold, "n_pages": n_pages,
             "rank_top3": obs, "fmt": s.get("answer_format")}

        # --- strategies at budget 5 ---
        # R: add next relevance-ranked pages
        m["R5"] = metrics(ranking[:5])
        # N: add adjacent pages ranked by relevance
        adj = []
        for o in obs:
            for d in (-1, 1):
                p = o + d
                if 1 <= p <= n_pages and p not in obs and p not in adj:
                    adj.append(p)
        adj.sort(key=lambda p: ranking.index(p) if p in ranking else 10**6)
        m["N5"] = metrics(obs + adj[:2])
        # H: add pages sharing a heading with observed pages
        heads = set()
        for o in obs:
            heads |= section_heads(pages[s["doc_id"]][o]["text"])
        same = [p for p in range(1, n_pages + 1) if p not in obs and p not in adj
                and section_heads(pages[s["doc_id"]][p]["text"]) & heads]
        same.sort(key=lambda p: ranking.index(p) if p in ranking else 10**6)
        m["H5"] = metrics(obs + same[:2])
        # NH: union adjacency-first then same-heading
        m["NH5"] = metrics(obs + (adj + same)[:2])

        # --- structural cues for missing pages ---
        obs_text = "\n".join(pages[s["doc_id"]][o]["text"] for o in obs)
        obs_caps = {(k.lower(), v.lower()) for k, v in CAP.findall(obs_text)}
        obs_pagerefs = {int(x) for x in PAGEREF.findall(obs_text)}
        missing = sorted(gold_set - set(obs))
        cues = []
        for mp in missing:
            mt = pages[s["doc_id"]][mp]["text"]
            mcap = {(k.lower(), v.lower()) for k, v in CAP.findall(mt)}
            cues.append({
                "page": mp,
                "adjacent": any(abs(mp - o) <= 1 for o in obs),
                "adjacent2": any(abs(mp - o) <= 2 for o in obs),
                "pageref": mp in obs_pagerefs,
                "caption_ref": bool(obs_caps & mcap),
                "continuation": bool(CONT.search(mt)),
                "heading_overlap": bool(section_heads(mt) & heads),
                "term_overlap": len(set(key_terms(s["question"])) & set(norm_tokens(mt))) > 0,
            })
        m["missing_cues"] = cues
        m["uncovered_at3"] = bool(missing)
        m["nearest_missing_rank"] = min([ranking.index(p) + 1 if p in ranking else 10**6 for p in missing], default=0)
        rows.append(m)

    # aggregates
    def rate(key):
        return sum(1 for r in rows if r[key]["coverage"]) / len(rows)
    def mrec(key):
        return statistics.mean(r[key]["recall"] for r in rows)

    agg = {"n": len(rows)}
    for k in ["R5", "N5", "H5", "NH5"]:
        agg[k] = {"coverage": rate(k), "mean_recall": mrec(k)}
    unc = [r for r in rows if r["uncovered_at3"]]
    cue_names = ["adjacent", "adjacent2", "pageref", "caption_ref", "continuation", "heading_overlap", "term_overlap"]
    agg["uncovered_at3"] = len(unc)
    agg["cue_prevalence_in_uncovered"] = {
        c: sum(1 for r in unc if any(x[c] for x in r["missing_cues"])) / len(unc)
        for c in cue_names
    }
    agg["any_structural_cue"] = sum(1 for r in unc if any(
        any(x[c] for c in ["adjacent", "pageref", "caption_ref", "continuation", "heading_overlap"]) for x in r["missing_cues"])) / len(unc)
    agg["nearest_missing_rank"] = {
        "median": statistics.median(r["nearest_missing_rank"] for r in unc),
        "le5": sum(1 for r in unc if r["nearest_missing_rank"] <= 5) / len(unc),
        "le10": sum(1 for r in unc if r["nearest_missing_rank"] <= 10) / len(unc),
        "rank1": sum(1 for r in unc if r["nearest_missing_rank"] == 1) / len(unc),
    }
    # stratified by evidence count
    strat = collections.defaultdict(lambda: {"n": 0, "R5": 0, "N5": 0, "NH5": 0})
    for r in rows:
        k = min(len(r["gold"]), 4)
        strat[k]["n"] += 1
        for s_ in ["R5", "N5", "NH5"]:
            strat[k][s_] += r[s_]["coverage"]
    agg["by_gold_count"] = {str(k): v for k, v in sorted(strat.items())}

    OUT.write_text(json.dumps({"aggregate": agg, "rows": rows}, ensure_ascii=False, indent=1))
    print(json.dumps(agg, indent=2))


if __name__ == "__main__":
    main()
