"""Aggregate the T107 headline numbers from committed result files.

Run: python -m src.t107.final_summary
"""
from __future__ import annotations

import json
from pathlib import Path

T107 = Path("research/results/T107")


def load(name):
    p = T107 / name
    return json.load(open(p)) if p.exists() else None


def main():
    out = {}
    out["s0_t106_audit"] = {
        "ambiguous_s0_true": load("s0_t106_audit.json")["ambiguous"]["s0_ambiguous_true"],
        "oracle_limit6_rescues": load("s0_t106_audit.json")["oracle_limit6"]["oracle_rescues"],
        "oracle_full_rescues": load("s0_t106_audit.json")["oracle_full"]["oracle_rescues"],
        "trig1_fired": load("s0_t106_audit.json")["trig1"]["stats"].get("trig_fired"),
        "trig1_on_observed_pages": load("s0_t106_audit.json")["trig1"]["stats"].get("trig_page_is_observed"),
    }
    if load("s0b_document_oracle.json"):
        o = load("s0b_document_oracle.json")
        out["s0b_document_oracle"] = {"n": o["n"], "literal_in_doc": o["literal_in_doc"],
                                      "reachable_raw_numbers": o["reachable_raw_numbers"]}
    if load("s1_binding_summary.json"):
        s = load("s1_binding_summary.json")
        out["s1_binding"] = {k: s[k] for k in (
            "n_clean", "n_numeric_gold", "containment", "independent_exact",
            "column_joint_exact", "oracle_column_exact", "single_column", "single_table")}
    if load("s1b_decomposition.json"):
        out["s1b_decomposition"] = load("s1b_decomposition.json")["categories"]
    if load("s2_decoy_summary.json"):
        s = load("s2_decoy_summary.json")
        out["s2_decoy"] = {k: s[k] for k in (
            "n", "gold_in_pool", "independent_exact", "joint_exact",
            "independent_inconsistent_error", "joint_saves", "joint_hurts")}
    if load("r1_retriever_eval_summary.json"):
        s = load("r1_retriever_eval_summary.json")
        out["r1_retriever_heldout"] = {k: s[k] for k in (
            "n", "containment", "independent_exact", "column_joint_exact")}
    for name, key in (("dev_v2_rescore.json", "dev_common60_v2"),
                      ("held_rescore.json", "heldout_common60")):
        if load(name):
            s = load(name)
            out[key] = {"methods": s["methods"], "paired": s["paired"]}
    if load("common_rescore.json"):
        s = load("common_rescore.json")
        out["dev_common60_v1"] = {"methods": s["methods"], "paired": s["paired"]}
    if load("e5_e6_comparison.json"):
        s = load("e5_e6_comparison.json")
        out["financial_cross_domain"] = {k: s[k] for k in (
            "n", "program_correct", "direct_correct", "program_vs_direct_wins",
            "losses", "mcnemar_p", "frozen_compiler_correct")}
    if load("program_data_summary.json"):
        s = load("program_data_summary.json")
        out["program_data"] = {k: s[k] for k in (
            "n_clean", "derived", "exec_ok", "verified", "verified_by_split")}
    for f in ("inducer_eval_finqa_dev_summary.json",):
        if load(f):
            out["inducer_finqa_dev"] = load(f)
    if load("inducer_eval_finqa_dev_zeroshot_summary.json"):
        out["inducer_finqa_dev_zeroshot"] = load("inducer_eval_finqa_dev_zeroshot_summary.json")
    if load("inducer_eval_pubtables_held_summary.json"):
        out["inducer_pubtables_held"] = load("inducer_eval_pubtables_held_summary.json")
    if load("inducer_eval_pubtables_held_pt_summary.json"):
        out["inducer_pubtables_held_adapted"] = load("inducer_eval_pubtables_held_pt_summary.json")
    if load("extra_rescore.json"):
        out["extra_and_combined_220"] = load("extra_rescore.json")
    (T107 / "final_summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()