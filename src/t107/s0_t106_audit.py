"""T107 S0.1: re-audit the three T106 caveats.

1. `ambiguous` flags in the 25-question unseen-company financial blind set.
2. Frozen-stack oracle re-run with NO per-role truncation (T106 used limit=6).
3. TRIG1 page permissions vs the REL/ADJ/RND/IDR unobserved-page pool.

Outputs: research/results/T107/s0_t106_audit.json
"""
from __future__ import annotations

import itertools
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, ".")

from src.t106.e3_frozen_oracle import (  # noqa: E402
    SAMPLES, match_template, role_candidates, roles_of,
)
from src.t105.e40_fin_scale import agrees  # noqa: E402

ROOT = Path("research/results/T107")
T106 = Path("research/results/T106")


def ambiguous_audit():
    rows = [json.loads(line) for line in open(T106 / "fin_blind_rows.jsonl")]
    per_arm = Counter()
    for row in rows:
        for arm, result in row.get("arms", {}).items():
            if result.get("ambiguous"):
                per_arm[arm] += 1
    return {
        "n_questions": len(rows),
        "per_arm_ambiguous_true": dict(per_arm),
        "s0_ambiguous_true": sum(
            1 for r in rows if (r.get("arms", {}).get("S0", {}) or {}).get("ambiguous")),
        "idr_sel_trigger_rule": "read only if S0.ambiguous or S0.status != 'ok'",
        "note": ("If every S0 ambiguous flag is false, IDR_SEL == IDR and the "
                 "interpretation-disambiguation trigger never fires."),
    }


def full_oracle_audit(limit=None):
    samples = json.load(open(SAMPLES))
    tenk = [s for s in samples if "10K" in s["doc_id"].upper()]
    e40 = {(r["doc"], r["question"]): r
           for r in json.load(open("research/results/T105/e40_fin_scale.json"))["rows"]}
    rows = []
    for s in tenk:
        q = s["question"]
        name, formula = match_template(q)
        if formula is None:
            continue
        actual = e40.get((s["doc_id"], q))
        if actual and actual["status"] == "ok" and actual.get("agree"):
            continue  # only residuals
        year = int(re.search(r"(20\d{2})", q).group(1)) if re.search(r"(20\d{2})", q) else 2021
        roles = roles_of(formula)
        per_role = {r: role_candidates(s["doc_id"], r, year, q, limit=limit) for r in roles}
        keys = [r for r in roles if per_role.get(r)]
        best = None
        combos = 0
        for choice in itertools.product(*[per_role[r] for r in keys]):
            combos += 1
            env = {r: c["value"] for r, c in zip(keys, choice)}
            if any(v is None for v in env.values()):
                continue
            try:
                value = eval(formula, {"__builtins__": {"abs": abs}}, env)
            except Exception:
                continue
            if agrees(value, s["answer"], q, {}, s["doc_id"]):
                score = sum(c["score"] for c in choice)
                if best is None or score > best["score"]:
                    best = {"value": value, "score": score,
                            "binding": {r: c for r, c in zip(keys, choice)}}
        rows.append({
            "doc": s["doc_id"], "question": q, "gold": s["answer"], "template": name,
            "formula": formula, "roles": roles,
            "candidate_counts": {r: len(per_role.get(r, [])) for r in roles},
            "combos": combos,
            "oracle_rescue": best is not None,
            "oracle_solution": best,
            "actual_status": (actual or {}).get("status"),
            "actual_value": (actual or {}).get("value"),
            "missing_role": sorted(r for r in keys if not per_role.get(r)),
        })
    return {
        "limit": limit,
        "n_residuals_with_template": len(rows),
        "oracle_rescues": sum(1 for r in rows if r["oracle_rescue"]),
        "residuals": rows,
        "by_missing_role": dict(Counter(
            tuple(r["missing_role"]) for r in rows if r["missing_role"])),
        "note": ("limit=None enumerates every frozen-parser candidate per role, so a "
                 "negative here rules out rescues inside the untruncated frozen pool."),
    }


def trig1_audit():
    from src.t104.controlled_acquire_fresh import load_fresh
    import pymupdf

    rows = [json.loads(line) for line in open(T106 / "table_blind_rows.jsonl")]
    docs = {d["id"]: d for d in load_fresh()}
    stats = Counter()
    per_row = []
    for row in rows:
        doc = docs.get(row["id"])
        if doc is None:
            stats["missing_doc"] += 1
            continue
        with pymupdf.open(doc["case"]["pdf"]) as document:
            n_pages = len(document)
        observed = set(row["observed_pages"])
        all_pages = [p for p in range(1, n_pages + 1) if p not in observed]
        trig_page = (row.get("arms", {}).get("TRIG1", {}) or {}).get("page")
        target = row["target_page"]
        in_pool = trig_page in all_pages if trig_page is not None else None
        stats["n"] += 1
        if trig_page is not None:
            stats["trig_fired"] += 1
            stats["trig_in_unobserved_pool"] += int(bool(in_pool))
            stats["trig_equals_target_minus_1"] += int(trig_page == target - 1)
            stats["trig_page_is_observed"] += int(trig_page in observed)
        other_pages = {
            arm: (row["arms"].get(arm, {}) or {}).get("page")
            for arm in ("REL", "ADJ", "RND", "IDR")
        }
        per_row.append({
            "id": row["id"], "target_page": target, "trig_page": trig_page,
            "trig_in_unobserved_pool": in_pool,
            "trig_equals_target_minus_1": trig_page == target - 1 if trig_page else None,
            "other_pages": other_pages,
        })
    # Paired TRIG1 result restricted to the same unobserved pool (all rows that pass).
    eligible = [r for r in rows
                if (r["arms"].get("TRIG1", {}) or {}).get("page") in
                set(range(1, 10_000)) - set(r["observed_pages"])]
    wins = sum(1 for r in eligible if r["arms"]["TRIG1"]["strict"] and not r["base"])
    losses = sum(1 for r in eligible if r["base"] and not r["arms"]["TRIG1"]["strict"])
    return {
        "stats": dict(stats),
        "paired_trig1_vs_base_eligible": {
            "n": len(eligible), "wins": wins, "losses": losses},
        "per_row": per_row,
        "note": ("TRIG1's page is conditioned on the gold target_page (target_page-1) or "
                 "on the model's selected header pages; it is not sampled from the same "
                 "unobserved-page pool as REL/ADJ/RND/IDR. Permission membership and "
                 "conditioning are reported separately."),
    }


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    out = {
        "ambiguous": ambiguous_audit(),
        "oracle_limit6": full_oracle_audit(limit=6),
        "oracle_full": full_oracle_audit(limit=None),
        "trig1": trig1_audit(),
    }
    (ROOT / "s0_t106_audit.json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps({k: (v if k == "ambiguous" else
                          {kk: vv for kk, vv in v.items() if kk not in ("residuals", "per_row")})
                      for k, v in out.items()}, indent=1)[:3000])


if __name__ == "__main__":
    main()