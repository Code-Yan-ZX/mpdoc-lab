"""Fresh-split controlled comparison: triggered vs always acquisition (112 docs)."""
import json
from collections import Counter, defaultdict
from pathlib import Path
from src.t091 import common
from src.t092 import study
from src.t104.controlled_acquire import repair_always

OUT = Path("research/results/T093_fresh")
OUT2 = Path("research/results/T094_val")
RES = Path("research/results/T104/controlled_acquire_fresh.json")


def load_fresh():
    observations = common.read_rows(OUT / "observations.jsonl") + common.read_rows(OUT2 / "observations.jsonl")
    references = common.keyed(common.read_rows(OUT / "cohort_reference.jsonl") +
                              common.read_rows(OUT2 / "cohort_reference.jsonl"))
    documents = []
    for obs in observations:
        ref = references[obs["id"]]
        case = obs["case"]
        if not case.get("row") or not case.get("target_part"):
            continue
        views = list(obs["views"])
        readable = [v for v in views if v.get("rows")]
        groups = defaultdict(list)
        for v in readable:
            groups[v["part_id"]].append(v)
        if not groups:
            continue
        parts = sorted(groups)
        meta = {}
        for part in parts:
            first = groups[part][0]
            meta[part] = {"part_id": first["part_id"], "page": first["page"],
                          "kind": first.get("kind"), "words": max(v.get("words", 0) for v in groups[part]),
                          "rows": sum(len(v.get("rows") or []) for v in groups[part])}
        documents.append({"id": obs["id"], "partition": obs.get("source_partition"),
                          "stratum": ref["stratum"], "case": case, "reference": ref,
                          "groups": {p: groups[p] for p in parts}, "parts": parts,
                          "meta": meta, "full_views": views})
    return documents


def main():
    docs = load_fresh()
    print("docs", len(docs), flush=True)
    rows = []
    for doc in docs:
        try:
            trig = study.repair(doc)
            always = repair_always(doc)
            rows.append({"id": doc["id"], "stratum": doc["stratum"],
                         "base": trig["base"]["strict"],
                         "triggered": trig["repaired"]["strict"],
                         "always": always["repaired"]["strict"],
                         "trig": trig["triggers"],
                         "trig_words": trig["actions"]["added_words"],
                         "always_words": always["actions"]["added_words"],
                         "always_scanned": always["actions"]["scanned_words"]})
        except Exception as exc:
            print("FAIL", doc["id"], type(exc).__name__, str(exc)[:60], flush=True)
    summ = {"n": len(rows),
            "base": sum(r["base"] for r in rows),
            "triggered": sum(r["triggered"] for r in rows),
            "always": sum(r["always"] for r in rows),
            "trig_wins": sum(1 for r in rows if r["triggered"] and not r["base"]),
            "trig_losses": sum(1 for r in rows if r["base"] and not r["triggered"]),
            "always_wins": sum(1 for r in rows if r["always"] and not r["base"]),
            "always_losses": sum(1 for r in rows if r["base"] and not r["always"]),
            "trig_words": sum(r["trig_words"] for r in rows),
            "always_words": sum(r["always_words"] for r in rows),
            "always_scanned": sum(r["always_scanned"] for r in rows),
            "by_stratum": {}}
    for s in ("missing_header", "repeated_header"):
        sub = [r for r in rows if r["stratum"] == s]
        summ["by_stratum"][s] = {"n": len(sub), "base": sum(r["base"] for r in sub),
                                 "triggered": sum(r["triggered"] for r in sub),
                                 "always": sum(r["always"] for r in sub)}
    RES.write_text(json.dumps({"summary": summ, "rows": rows}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
