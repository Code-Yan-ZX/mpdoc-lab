"""T106 Stage 0: corrected read-only reanalysis of T105 E40/E42/E52/E58/E59.

No new model calls. Every number is recomputed from committed T105/T104 outputs.
Outputs: research/results/T106/t105_reaudit.json
"""
from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, ".")
from src.t104.fin_template import run_case as original_run_case  # noqa: E402
from src.t105.e40_fin_scale import agrees  # noqa: E402
from src.t105.e58_selective_doclens import (  # noqa: E402
    GROUPS, fit_logistic, jaccard, norm, predict, tokens,
)

OUT = Path("research/results/T105")
ROOT = Path("research/results/T104")
DEST = Path("research/results/T106")
SAMPLES = "/DataDisk2/yzx/doct/artifacts/data/MMLongBench/samples.json"
SEED = 20261221


def pre_registered_keys():
    keys = set()
    for name in ("fin_auto_dev_gpt6luna.jsonl", "fin_holdout_gpt6luna.jsonl"):
        for line in open(ROOT / name):
            row = json.loads(line)
            keys.add((row["doc_id"], row["question"]))
    return keys


def e40_split():
    data = json.load(open(OUT / "e40_fin_scale.json"))
    keys = pre_registered_keys()
    rows = data["rows"]
    for row in rows:
        row["pre_registered"] = (row["doc"], row["question"]) in keys
    groups = {}
    for name, subset in (("pre_registered_25", [r for r in rows if r["pre_registered"]]),
                         ("new_58", [r for r in rows if not r["pre_registered"]])):
        answered = [r for r in subset if r["status"] == "ok"]
        judged = [r for r in answered if r["agree"] is not None]
        groups[name] = {
            "n": len(subset),
            "status": dict(Counter(r["status"].split(":")[0] for r in subset)),
            "answered": len(answered),
            "coverage": round(len(answered) / len(subset), 4) if subset else None,
            "correct": sum(bool(r["agree"]) for r in judged),
            "judged": len(judged),
            "accuracy_on_answered": round(sum(bool(r["agree"]) for r in judged) / len(judged), 4)
            if judged else None,
        }
    # Original T104 library (no EXTRA, no question-aware ground_best) on the 58.
    originals = []
    for row in rows:
        value, status, detail = original_run_case(row["doc"], row["question"])
        ok = agrees(value, row["gold"], row["question"], detail, row["doc"]) \
            if status == "ok" else None
        originals.append({"doc": row["doc"], "question": row["question"],
                          "pre_registered": row["pre_registered"], "status": status,
                          "value": value, "gold": row["gold"], "agree": ok})
    orig_group = {}
    for name, subset in (("pre_registered_25", [r for r in originals if r["pre_registered"]]),
                         ("new_58", [r for r in originals if not r["pre_registered"]])):
        answered = [r for r in subset if r["status"] == "ok"]
        judged = [r for r in answered if r["agree"] is not None]
        orig_group[name] = {
            "n": len(subset), "answered": len(answered),
            "coverage": round(len(answered) / len(subset), 4),
            "correct": sum(bool(r["agree"]) for r in judged), "judged": len(judged),
            "accuracy_on_answered": round(sum(bool(r["agree"]) for r in judged) / len(judged), 4)
            if judged else None,
        }
    return {"e40_groups": groups, "original_library": orig_group,
            "delta_new58": {
                "extra_library_answered": groups["new_58"]["answered"],
                "extra_library_correct": groups["new_58"]["correct"],
                "original_library_answered": orig_group["new_58"]["answered"],
                "original_library_correct": orig_group["new_58"]["correct"],
            }}


def e42_fallback():
    data = json.load(open(OUT / "e42_regime_policy.json"))
    rows = data["rows"]
    fallback = [r for r in rows if r["chosen_arm"] == "general"
                and r["routed_family"] != "other"]
    other = [r for r in rows if r["routed_family"] == "other"]
    return {
        "n": len(rows),
        "answered_or_scored": len(rows),
        "policy_correct": sum(r["correct"] for r in rows),
        "policy_accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4),
        "cross_family_fallbacks": len(fallback),
        "cross_family_fallback_correct": sum(r["correct"] for r in fallback),
        "cross_family_fallback_rows": fallback,
        "other_routes": len(other),
        "other_rows": other,
        "note": "Every row is scored on the full 116 denominator; fallback is the general "
                "reader, never an exclusion.",
    }


def e52_join():
    general = []
    for line in open("research/results/T049/judgments.jsonl"):
        row = json.loads(line)
        if row["arm"] == "B_doclens" and row["split"] == "formal":
            rj = row.get("raw_judgment") or {}
            general.append({"doc": rj.get("doc_id") or "unknown",
                            "question": rj.get("question"), "subset": "general",
                            "semantic_correct": bool(row.get("score"))})
    doclens_style = [json.loads(line) for line in
                     open(OUT / "e51_fin_doclens_style_judge_resolved.jsonl")]
    compiler = []
    for name in ("fin_auto_dev_gpt6luna.jsonl", "fin_holdout_gpt6luna.jsonl"):
        compiler.extend(json.loads(line) for line in open(ROOT / name))
    typed = {}
    for row in compiler:
        typed[(row.get("doc_id"), row.get("question"))] = bool(row.get("score"))
    sem = {}
    for row in doclens_style:
        sem[(row.get("doc_id"), row.get("question"))] = bool(row.get("score"))
    matched = set(sem) & set(typed)
    financial = [{"doc": d, "question": q, "subset": "financial",
                  "semantic_correct": sem[(d, q)], "typed_correct": typed[(d, q)]}
                 for (d, q) in sorted(matched)]
    unmatched = {"doclens_only": len(set(sem) - set(typed)),
                 "compiler_only": len(set(typed) - set(sem)),
                 "matched": len(matched)}
    for row in general:
        row["typed_correct"] = False
    rows = general + financial

    def keyword_route(row):
        doc = str(row["doc"]).upper()
        is_10k = "10K" in doc or "10-K" in doc
        return "typed" if is_10k and re.search(
            r"ratio|margin|turnover|return on|\broa\b|\broe\b|debt|equity|cash flow|ebitda|"
            r"capitalization|tax rate|\bdpo\b|asset|liabilit|inventory|receivable|payable",
            row["question"] or "", re.I) else "semantic"

    for row in rows:
        row["oracle_arm"] = "typed" if row["subset"] == "financial" else "semantic"
        row["keyword_arm"] = keyword_route(row)
        row["oracle_correct"] = (row["typed_correct"] if row["oracle_arm"] == "typed"
                                 else row["semantic_correct"])
        row["keyword_correct"] = (row["typed_correct"] if row["keyword_arm"] == "typed"
                                  else row["semantic_correct"])
    n = len(rows)
    return {
        "n": n, "general": len(general), "financial": len(financial),
        "unmatched": unmatched,
        "semantic_all_correct": sum(bool(r["semantic_correct"]) for r in rows),
        "typed_all_correct": sum(bool(r["typed_correct"]) for r in rows),
        "oracle_router_correct": sum(bool(r["oracle_correct"]) for r in rows),
        "keyword_router_correct": sum(bool(r["keyword_correct"]) for r in rows),
        "keyword_typed_financial": sum(1 for r in financial
                                       if r["keyword_arm"] == "typed"),
        "keyword_typed_general": sum(1 for r in general
                                     if r["keyword_arm"] == "typed"),
        "accuracies": {
            "semantic_all": round(sum(bool(r["semantic_correct"]) for r in rows) / n, 4),
            "typed_all": round(sum(bool(r["typed_correct"]) for r in rows) / n, 4),
            "oracle_router": round(sum(bool(r["oracle_correct"]) for r in rows) / n, 4),
            "keyword_router": round(sum(bool(r["keyword_correct"]) for r in rows) / n, 4),
        },
    }


def cluster_bootstrap(values_by_doc, draws=4000, seed=SEED):
    docs = sorted(values_by_doc)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(draws):
        pick = rng.integers(0, len(docs), len(docs))
        vals = np.concatenate([values_by_doc[docs[i]] for i in pick])
        out.append(float(vals.mean()))
    return [round(float(np.quantile(out, .025)), 4),
            round(float(np.quantile(out, .975)), 4)]


def e58_corrected():
    doclens = {}
    for line in open("research/results/T049/judgments.jsonl"):
        row = json.loads(line)
        if row["arm"] == "B_doclens" and row["split"] == "formal":
            rj = row.get("raw_judgment") or {}
            # sample_id is the unique key; (doc_id, question) has 7 duplicate pairs.
            doclens[row["sample_id"]] = {
                "score": bool(row.get("score")),
                "answer": rj.get("predicted_answer"),
                "group": row.get("group"), "doc": rj.get("doc_id") or "unknown",
            }
    ours = {r["sample_id"]: r
            for r in json.load(open(OUT / "e50_doclens_compare_3b.json"))["rows"]}
    rows = []
    for key, d in doclens.items():
        o = ours.get(key)
        if not o:
            continue
        da, oa = d["answer"], o.get("answer_top2")
        rows.append({
            "sample_id": key, "doc": d["doc"], "group": d["group"] or "unknown",
            "doclens_correct": d["score"],
            "features": [
                jaccard(oa, da),
                1.0 if norm(oa) == norm(da) else 0.0,
                1.0 if o.get("agree") else 0.0,
                len(tokens(oa)) / 10.0,
                len(tokens(da)) / 10.0,
                1.0 if norm(oa) in ("not answerable", "none", "") else 0.0,
            ] + [1.0 if (d["group"] or "") == g else 0.0 for g in GROUPS],
        })
    y = np.array([int(r["doclens_correct"]) for r in rows])
    docs = sorted({r["doc"] for r in rows})
    pred = np.zeros(len(rows))
    for doc in docs:
        train = [i for i, r in enumerate(rows) if r["doc"] != doc]
        test = [i for i, r in enumerate(rows) if r["doc"] == doc]
        if not test or len(train) < 20:
            continue
        ytr = y[train]
        if ytr.sum() == 0 or ytr.sum() == len(ytr):
            continue
        model = fit_logistic(np.array([rows[i]["features"] for i in train]), ytr)
        pred[test] = predict(model, np.array([rows[i]["features"] for i in test]))
    order = np.argsort(-pred)
    n_matched, n_full = len(y), len(doclens)
    full_correct = sum(bool(d["score"]) for d in doclens.values())
    rng = np.random.default_rng(SEED)
    frontier = {}
    for coverage in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
        k = max(1, int(round(coverage * n_matched)))
        picked = order[:k]
        prec = float(y[picked].mean())
        # random-subset expectation and 95% interval over matched items
        rand = sorted(float(y[rng.choice(n_matched, k, replace=False)].mean())
                      for _ in range(4000))
        # document-clustered bootstrap of the selective precision at this k
        by_doc = defaultdict(list)
        for rank, idx in enumerate(order):
            by_doc[rows[idx]["doc"]].append((rank, int(y[idx])))
        # recompute selection per bootstrap doc resample: keep top k by rank
        boot = []
        for _ in range(2000):
            pick_docs = [docs[i] for i in rng.integers(0, len(docs), len(docs))]
            candidates = []
            for doc in pick_docs:
                candidates.extend(by_doc[doc])
            candidates.sort()
            boot.append(float(np.mean([label for _, label in candidates[:k]])))
        # full-denominator view: the 7 unmatched are unselectable at any coverage
        full_k = max(1, int(round(coverage * n_full)))
        full_precision = float(y[picked].sum() / full_k) if full_k else 0.0
        frontier[str(coverage)] = {
            "k_matched": k, "k_full_denominator": full_k,
            "precision_matched": round(prec, 4),
            "precision_full_denominator": round(full_precision, 4),
            "random_expected": round(float(y.mean()), 4),
            "random_ci95": [round(rand[100], 4), round(rand[-100], 4)],
            "selective_cluster_ci95": [round(float(np.quantile(boot, .025)), 4),
                                       round(float(np.quantile(boot, .975)), 4)],
            "oracle_precision": 1.0,
        }
    # AUC of the learned ranking for DocLens correctness (matched).
    pos, neg = pred[y == 1], pred[y == 0]
    auc = float(np.mean([(p > q) + 0.5 * (p == q) for p in pos for q in neg])) \
        if len(pos) and len(neg) else None
    return {
        "doclens_full_160": {"n": n_full, "correct": full_correct,
                             "accuracy": round(full_correct / n_full, 4)},
        "matched_153": {"n": n_matched, "documents": len(docs),
                        "doclens_correct": int(y.sum()),
                        "accuracy": round(float(y.mean()), 4)},
        "missing_7": n_full - n_matched,
        "join_key": "sample_id",
        "key_collision_note": (
            "The earlier 153-question matched sample came from joining on "
            "(doc_id, question), which collides on 7 duplicate pairs; sample_id recovers "
            "all 160 and removes the apparent 7 missing questions."),
        "auc_learned_ranking": round(auc, 4) if auc is not None else None,
        "frontier_learned": frontier,
        "note": "The old 'doclens_precision' column equalled 'precision' by construction; "
                "it is replaced by full-denominator, random-subset and oracle baselines.",
    }


def e59_union():
    data = json.load(open(OUT / "e59_three_family.json"))
    data["baselines_undefined_rule"] = (
        "Per-family rows are the fair comparison. Union baselines are coverage/composition "
        "statements: an undefined family is scored 0 only for the union total, not as a "
        "per-family accuracy.")
    return data


def main():
    result = {
        "e40_split": e40_split(),
        "e42_fallback": e42_fallback(),
        "e52_join": e52_join(),
        "e58_corrected": e58_corrected(),
        "e59_union": e59_union(),
    }
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "t105_reaudit.json").write_text(json.dumps(result, indent=1) + "\n")
    slim = {k: (v if k != "e42_fallback" else
                {kk: vv for kk, vv in v.items() if not kk.endswith("_rows")})
            for k, v in result.items() if k != "e59_union"}
    print(json.dumps(slim, indent=2))


if __name__ == "__main__":
    main()