"""T104 controlled arm: certificate-triggered vs always-acquire on cross-page tables.

Reuses T092's frozen views/binding/repair operators. Adds an 'always' trigger that
performs the same expand+search action on every document, to measure the cost/accuracy
Pareto of the structural certificate against never-acquire and always-acquire.
"""
import json
from collections import Counter
from pathlib import Path
import pymupdf
from src.t091 import common
from src.t092 import study

OUT = Path("research/results/T104/controlled_acquire.json")
CONFIG = dict(study.DEFAULT)


def repair_always(doc, config=CONFIG):
    views = common.views_for(doc, doc["parts"])
    base_prediction, base_result = study._prediction(doc, views)
    base_profile = study._profile(doc, views)
    page = doc["case"]["row"]["page"]
    pages = [page - back for back in range(1, config["search_back"] + 1)]
    with pymupdf.open(doc["case"]["pdf"]) as document:
        expanded = study._expand(document, doc, config["delta"]) if config["expand"] else []
        searched, scanned = (study._search(document, doc, pages, config["tokens"],
                                           config["group_search"]) if config["search"] else ([], 0))
    added = expanded + searched
    rewritten = views + added
    repaired_prediction, repaired_result = study._prediction(doc, rewritten)
    repaired_profile = study._profile(doc, rewritten)
    return {
        "id": doc["id"], "partition": doc["partition"], "stratum": doc["stratum"],
        "triggers": ["always"], "pages_searched": pages,
        "base": {"strict": base_result["strict_pair"], "certified": base_profile["certified"]},
        "repaired": {"strict": repaired_result["strict_pair"],
                     "certified": repaired_profile["certified"]},
        "actions": {"expanded_views": len(expanded), "searched_views": len(searched),
                    "added_words": sum(v["words"] for v in added),
                    "scanned_words": scanned},
    }


def main():
    docs = common.load_documents()
    print("docs", len(docs), flush=True)
    rows = []
    for doc in docs:
        try:
            rows.append(repair_always(doc))
        except Exception as exc:
            print("FAIL", doc["id"], type(exc).__name__, str(exc)[:80], flush=True)
    summary = {
        "arm": "always", "n": len(rows),
        "base_strict": sum(r["base"]["strict"] for r in rows),
        "repaired_strict": sum(r["repaired"]["strict"] for r in rows),
        "wins": sum(1 for r in rows if r["repaired"]["strict"] and not r["base"]["strict"]),
        "losses": sum(1 for r in rows if r["base"]["strict"] and not r["repaired"]["strict"]),
        "added_words": sum(r["actions"]["added_words"] for r in rows),
        "scanned_words": sum(r["actions"]["scanned_words"] for r in rows),
        "base_certified": sum(r["base"]["certified"] for r in rows),
        "repaired_certified": sum(r["repaired"]["certified"] for r in rows),
    }
    summary["delta_pp"] = round(100 * (summary["repaired_strict"] - summary["base_strict"]) / len(rows), 4)
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k in
                      ["n", "base_strict", "repaired_strict", "wins", "losses",
                       "added_words", "scanned_words", "delta_pp"]}, indent=1))


if __name__ == "__main__":
    main()
