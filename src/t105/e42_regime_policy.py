"""T105 E42: a regime-routed policy over the three natural table families.

The arms in E21/E29/E30/E39 are separate. This experiment asks whether a single policy that
routes on the **question's operation** — without seeing the gold answer or the family label —
matches the best arm per family and beats the best fixed policy.

Router: question text only (sum / order-statistic / row-cell keywords). The policy then
uses the regime's arm:

  row-cell  -> schema-guided 3B reader on the evidence pages (E21)
  order     -> MinerU column selection + exact operation (E29)
  sum       -> MinerU column selection + exact sum (E30)

Baselines: the general 3B reader on the same questions (E39), and each fixed arm on all
questions. The oracle column selects the correct arm per question and is an upper bound.

Outputs: research/results/T105/e42_regime_policy.json
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

OUT = Path("research/results/T105")


def doc_of(qid):
    match = re.match(r"(PMC\d+)", qid)
    return match.group(1) if match else qid.split("__")[0]


def cluster_ci(by_doc, draws=4000, seed=0):
    docs = sorted(by_doc)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        pick = rng.integers(0, len(docs), len(docs))
        vals = np.concatenate([by_doc[docs[i]] for i in pick])
        out.append(float(vals.mean()))
    return [round(float(np.quantile(out, .025)), 4),
            round(float(np.quantile(out, .975)), 4)]


def correct(value, gold):
    try:
        return value is not None and abs(float(value) - float(
            str(gold).replace(",", ""))) <= max(1e-6, 1e-4 * abs(float(gold)))
    except Exception:
        return False


def route(question):
    q = question.lower()
    if re.search(r"\bsum\b|summed|\bcombined\b|aggregate|total of|add up|in total",
                 q):
        return "sum"
    if re.search(r"largest|smallest|maximum|minimum|\bmax\b|\bmin\b|range|second", q):
        return "order"
    if re.search(r"difference|ratio|compare|greater|less|how much", q):
        return "rowcell"
    return "other"


def load_arms():
    rowcell = json.load(open(OUT / "e21_vlm_fullpage.json"))
    order = json.load(open(OUT / "e29_mineru_order.json"))["rows"]
    sums = json.load(open(OUT / "e30_mineru_sum.json"))["rows"]
    general = json.load(open(OUT / "e39_general_reader.json"))
    arms = {}
    for row in rowcell:
        arms.setdefault(row["qid"], {})["rowcell"] = (
            row.get("value"), correct(row.get("value"), row.get("gold")), row["gold"])
    for row in order:
        arms.setdefault(row["qid"], {})["order"] = (
            row.get("value"), correct(row.get("value"), row.get("gold")), row["gold"])
    for row in sums:
        arms.setdefault(row["qid"], {})["sum"] = (
            row.get("value"), correct(row.get("value"), row.get("gold")), row["gold"])
    for row in general:
        arms.setdefault(row["qid"], {})["general"] = (
            row.get("value"), correct(row.get("value"), row.get("gold")), row["gold"])
    return arms


def main():
    arms = load_arms()
    # True family: the arm key that exists among rowcell/order/sum.
    questions = {}
    for qid, by_arm in arms.items():
        family = next((f for f in ("rowcell", "order", "sum") if f in by_arm), None)
        if not family:
            continue
        questions[qid] = {"family": family, "gold": by_arm[family][2]}
    # Question text for routing.
    qtext = {}
    for name in ("pubtables_cell_full.json", "pubtables_extremes.json",
                 "pubtables_sum_policy40.json"):
        for row in json.load(open(f"research/results/T104/{name}")):
            qtext[row["qid"]] = row["question"]
    rows = []
    for qid, meta in questions.items():
        text = qtext.get(qid, "")
        predicted = route(text)
        chosen = predicted if predicted in meta["family"] else "general"
        # If the router picks another family, fall back to the general reader.
        if predicted in ("rowcell", "order", "sum") and predicted != meta["family"]:
            chosen = "general"
        value, ok, _ = arms[qid].get(chosen, (None, False, meta["gold"]))
        rows.append({"qid": qid, "doc": doc_of(qid), "true_family": meta["family"],
                     "routed_family": predicted, "chosen_arm": chosen,
                     "correct": bool(ok), "value": value,
                     "general_correct": bool(arms[qid]["general"][1])})
    router_acc = sum(r["true_family"] == r["routed_family"] for r in rows) / len(rows)
    summary = {
        "n": len(rows),
        "router_accuracy": round(router_acc, 4),
        "router_confusion": {
            f"{true}->{pred}": count
            for (true, pred), count in Counter(
                (r["true_family"], r["routed_family"]) for r in rows).items()
        },
        "policy_correct": sum(r["correct"] for r in rows),
        "policy_accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4),
        "general_correct": sum(bool(arms[r["qid"]]["general"][1]) for r in rows),
        "general_accuracy": round(sum(bool(arms[r["qid"]]["general"][1])
                                      for r in rows) / len(rows), 4),
        "by_family": {},
    }
    for family in ("rowcell", "order", "sum"):
        subset = [r for r in rows if r["true_family"] == family]
        arm_name = family
        summary["by_family"][family] = {
            "n": len(subset),
            "fixed_arm_correct": sum(bool(arms[r["qid"]][arm_name][1]) for r in subset),
            "policy_correct": sum(r["correct"] for r in subset),
            "general_correct": sum(bool(arms[r["qid"]]["general"][1]) for r in subset),
        }
    by_doc = defaultdict(list)
    gen_by_doc = defaultdict(list)
    delta_by_doc = defaultdict(list)
    for row in rows:
        by_doc[row["doc"]].append(int(row["correct"]))
        gen_by_doc[row["doc"]].append(int(row["general_correct"]))
        delta_by_doc[row["doc"]].append(int(row["correct"]) - int(row["general_correct"]))
    summary["cluster_ci"] = {
        "documents": len(by_doc),
        "policy_ci": cluster_ci(by_doc),
        "general_ci": cluster_ci(gen_by_doc),
        "delta_ci": cluster_ci(delta_by_doc),
        "policy_wins": sum(1 for r in rows if r["correct"] and not r["general_correct"]),
        "general_wins": sum(1 for r in rows if r["general_correct"] and not r["correct"]),
    }
    (OUT / "e42_regime_policy.json").write_text(
        json.dumps({"summary": summary, "rows": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()