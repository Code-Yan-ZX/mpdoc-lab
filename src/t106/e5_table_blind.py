"""T106 Stage 3: one-page blind header re-read on 112 unseen cross-page table documents.

Cohort: T104 controlled_acquire_fresh (T093_fresh 39 + T094_val 73), PubTables-v2 test
PDFs not used by T083/T089/T090/T092. Document-disjoint from T092 design.

Arms, paired per document, one page scanned each:
  S0      observed views only
  REL     page by BM25(role labels)
  ADJ     page immediately before the target row page
  RND     random unobserved page
  IDR     page maximizing presence of the *missing* role labels (interpretation discriminator)
  ORACLE  the gold source-header page (diagnostic)
  T092    existing certificate-triggered expand+search (different budget; reference only)

Outputs: research/results/T106/table_blind_rows.jsonl
         research/results/T106/table_blind_summary.json
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pymupdf

sys.path.insert(0, ".")
from src.t091 import common  # noqa: E402
from src.t092 import study  # noqa: E402
from src.t104.controlled_acquire_fresh import load_fresh  # noqa: E402

ROOT = Path("research/results/T106")
SEED = 20261221


def bm25_page(texts, page, query_tokens):
    tokens = [t for t in query_tokens if len(t) >= 3]
    text = texts.get(page, "").lower()
    score = 0.0
    for token in tokens:
        tf = text.count(token)
        score += tf / (tf + 1.5)
    return score


def idr_page(texts, pages, missing_roles, target_page):
    def score(page):
        text = texts.get(page, "").lower()
        hits = sum(1 for role in missing_roles if role.lower() in text)
        # prefer pages close to, and before, the target row page
        distance = abs(page - target_page)
        before = 1 if page <= target_page else 0
        return (hits, before, -distance, -page)
    return max(pages, key=score)


def main():
    docs = load_fresh()
    print("docs", len(docs), flush=True)
    rng = np.random.default_rng(SEED)
    rows = []
    for i, doc in enumerate(docs):
        views = common.views_for(doc, doc["parts"])
        base_pred, base_result = study._prediction(doc, views)
        observed = {meta["page"] for meta in doc["meta"].values()}
        target_page = doc["case"]["row"]["page"]
        roles = doc["case"]["roles"]
        missing = [role for role, edge in zip(roles, base_pred["edges"]) if edge is None]
        with pymupdf.open(doc["case"]["pdf"]) as document:
            texts = {p + 1: page.get_text() for p, page in enumerate(document)}
            n_pages = len(document)
            all_pages = [p for p in range(1, n_pages + 1) if p not in observed]
            oracle_pages = []
            for key in ("source_headers", "target_headers"):
                for header in doc["reference"].get(key, []) or []:
                    if not isinstance(header, dict) or header.get("page") is None:
                        continue
                    if header["page"] not in observed:
                        oracle_pages.append(header["page"])
            oracle_page = oracle_pages[0] if oracle_pages else None
            expanded = study._expand(document, doc, 24)
            arms = {}
            for arm in ("EXP", "REL", "ADJ", "RND", "IDR"):
                if arm == "EXP" or not all_pages:
                    page = None
                elif arm == "REL":
                    page = max(all_pages, key=lambda p: (
                        bm25_page(texts, p, roles), -abs(p - target_page), -p))
                elif arm == "ADJ":
                    page = min(all_pages, key=lambda p: (abs(p - (target_page - 1)), p))
                elif arm == "RND":
                    page = int(rng.choice(all_pages))
                else:
                    page = idr_page(texts, all_pages, missing or roles, target_page)
                t0 = time.perf_counter()
                searched, scanned = ([], 0)
                if page is not None:
                    searched, scanned = study._search(document, doc, [page], tokens=False,
                                                      group_search=True)
                added = expanded + searched
                pred, result = study._prediction(doc, views + added)
                arms[arm] = {"page": page, "strict": result["strict_pair"],
                             "added_words": sum(v.get("words", 0) for v in added),
                             "expansion_words": sum(v.get("words", 0) for v in expanded),
                             "scanned_words": scanned,
                             "seconds": round(time.perf_counter() - t0, 4)}
            # T092 certificate decides whether to read; one page only (same page budget).
            trigger_pages = []
            if any(edge is None for edge in base_pred["edges"]):
                trigger_pages = [target_page - 1]
            else:
                selected_pages = [edge["header_page"] for edge in base_pred["edges"] if edge]
                if selected_pages and min(selected_pages) <= target_page - 2:
                    trigger_pages = list(range(min(selected_pages) + 1, target_page))
            trig_page = trigger_pages[0] if trigger_pages else None
            t0 = time.perf_counter()
            trig_searched, trig_scanned = ([], 0)
            if trig_page is not None:
                trig_searched, trig_scanned = study._search(
                    document, doc, [trig_page], tokens=False, group_search=True)
            trig_added = expanded + trig_searched
            _, trig_result = study._prediction(doc, views + trig_added)
            arms["TRIG1"] = {"page": trig_page, "strict": trig_result["strict_pair"],
                             "added_words": sum(v.get("words", 0) for v in trig_added),
                             "expansion_words": sum(v.get("words", 0) for v in expanded),
                             "scanned_words": trig_scanned,
                             "seconds": round(time.perf_counter() - t0, 4)}
            # oracle
            if oracle_page is None:
                oracle = {"page": None, "strict": base_result["strict_pair"],
                          "added_words": 0, "scanned_words": 0, "seconds": 0.0}
            else:
                t0 = time.perf_counter()
                searched, scanned = study._search(document, doc, [oracle_page], tokens=False,
                                                  group_search=True)
                added = expanded + searched
                pred, result = study._prediction(doc, views + added)
                oracle = {"page": oracle_page, "strict": result["strict_pair"],
                          "added_words": sum(v.get("words", 0) for v in added),
                          "expansion_words": sum(v.get("words", 0) for v in expanded),
                          "scanned_words": scanned,
                          "seconds": round(time.perf_counter() - t0, 4)}
        rows.append({"id": doc["id"], "stratum": doc["stratum"],
                     "target_page": target_page, "observed_pages": sorted(observed),
                     "missing_roles": missing, "base": base_result["strict_pair"],
                     "arms": arms, "oracle": oracle})
        if (i + 1) % 20 == 0:
            print("done", i + 1, flush=True)
    with (ROOT / "table_blind_rows.jsonl").open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    arms = ("EXP", "REL", "ADJ", "RND", "IDR", "TRIG1")
    summary = {"n": len(rows), "documents": len(rows),
               "base": sum(r["base"] for r in rows),
               "base_accuracy": round(sum(r["base"] for r in rows) / len(rows), 4),
               "arms": {}, "by_stratum": {}}
    for arm in arms + ("ORACLE",):
        correct = sum(r["arms"][arm]["strict"] if arm != "ORACLE" else r["oracle"]["strict"]
                      for r in rows)
        rescues = sum(1 for r in rows
                      if (r["arms"][arm]["strict"] if arm != "ORACLE" else r["oracle"]["strict"])
                      and not r["base"])
        regressions = sum(1 for r in rows
                          if r["base"]
                          and not (r["arms"][arm]["strict"] if arm != "ORACLE"
                                   else r["oracle"]["strict"]))
        added = sum(r["arms"][arm]["added_words"] if arm != "ORACLE"
                    else r["oracle"]["added_words"] for r in rows)
        scanned = sum(r["arms"][arm]["scanned_words"] if arm != "ORACLE"
                      else r["oracle"]["scanned_words"] for r in rows)
        secs = sum(r["arms"][arm]["seconds"] if arm != "ORACLE"
                   else r["oracle"]["seconds"] for r in rows)
        summary["arms"][arm] = {"correct": correct, "accuracy": round(correct / len(rows), 4),
                                "rescues": rescues, "regressions": regressions,
                                "added_words": added, "scanned_words": scanned,
                                "seconds": round(secs, 2),
                                "read_rate": round(sum(
                                    1 for r in rows
                                    if (r["arms"][arm]["page"] if arm != "ORACLE"
                                        else r["oracle"]["page"]) is not None) / len(rows), 4)}
    for stratum in ("missing_header", "repeated_header"):
        sub = [r for r in rows if r["stratum"] == stratum]
        summary["by_stratum"][stratum] = {
            "n": len(sub), "base": sum(r["base"] for r in sub),
            **{arm: sum(r["arms"][arm]["strict"] for r in sub) for arm in arms},
            "ORACLE": sum(r["oracle"]["strict"] for r in sub),
        }
    # document-clustered bootstrap for IDR - S0
    diffs = [int(r["arms"]["IDR"]["strict"]) - int(r["base"]) for r in rows]
    rng2 = np.random.default_rng(SEED)
    boot = []
    for _ in range(4000):
        pick = rng2.integers(0, len(diffs), len(diffs))
        boot.append(float(np.mean([diffs[i] for i in pick])))
    summary["IDR_minus_S0"] = round(float(np.mean(diffs)), 4)
    summary["IDR_minus_S0_cluster_ci95"] = [
        round(float(np.quantile(boot, .025)), 4), round(float(np.quantile(boot, .975)), 4)]
    summary["note"] = ("One page scanned per arm. The T092 triggered result is not rerun "
                       "here; its fresh value is 108/112 from controlled_acquire_fresh.json "
                       "at a different (expand+search) budget.")
    (ROOT / "table_blind_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()