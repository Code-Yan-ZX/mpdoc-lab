#!/usr/bin/env python3
"""CPU-only descriptive replay of existing standing-label complementarity.

Does not import model clients/evaluators, read answer keys, regrade, or select a
new scientific winner. Oracle unions are explicitly hindsight diagnostics.
"""
import csv
import hashlib
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/results/T058/complementarity"
INPUTS = {}


def read(path, mode="json"):
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    raw = p.read_bytes()
    INPUTS[str(p)] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    if mode == "rows":
        return [json.loads(line) for line in raw.splitlines() if line.strip()]
    if mode == "csv":
        return list(csv.DictReader(raw.decode().splitlines()))
    return json.loads(raw)


def save(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def save_rows(name, value):
    (OUT / name).write_text("".join(json.dumps(v, ensure_ascii=False, sort_keys=True) + "\n" for v in value))


def save_joint_csv(name, rows, arms):
    fields=["sample_id","doc_id","pdf_sha256","question"]
    fields += [f"{a}:{key}"for a in arms for key in ["score","prediction","execution_status","pages_for_qa"]]
    with (OUT/name).open("w",newline="")as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for row in rows:
            out={k:row[k]for k in fields[:4]}
            for a in arms:
                for key in ["score","prediction","execution_status","pages_for_qa"]:
                    value=row["methods"][a][key]
                    out[f"{a}:{key}"]=json.dumps(value)if isinstance(value,list)else value
            writer.writerow(out)


def keyed(rows):
    d = {row["sample_id"]: row for row in rows}
    assert len(d) == len(rows), "Duplicate sample identity"
    return d


def compare(rows, a, b):
    wins = [r["sample_id"] for r in rows if r["methods"][b]["score"] > r["methods"][a]["score"]]
    losses = [r["sample_id"] for r in rows if r["methods"][b]["score"] < r["methods"][a]["score"]]
    both_correct = sum(r["methods"][a]["score"] == r["methods"][b]["score"] == 1 for r in rows)
    union = both_correct + len(wins) + len(losses)
    discordance_by_execution={}
    for direction,ids in [("b_wins",wins),("b_losses",losses)]:
        buckets=defaultdict(list)
        for r in rows:
            if r["sample_id"]not in ids:continue
            key=f"a_failure{int(r['methods'][a]['execution_failure'])}_b_failure{int(r['methods'][b]['execution_failure'])}"
            buckets[key].append(r["sample_id"])
        discordance_by_execution[direction]={k:dict(n=len(v),sample_ids=v)for k,v in sorted(buckets.items())}
    return dict(a=a, b=b, n=len(rows), a_correct=both_correct + len(losses), b_correct=both_correct + len(wins),
                b_wins=len(wins), b_losses=len(losses), both_correct=both_correct,
                both_incorrect=len(rows)-union, hindsight_oracle_union=union,
                hindsight_union_gain_over_stronger=union-max(both_correct+len(wins),both_correct+len(losses)),
                win_ids=wins, loss_ids=losses,discordance_by_execution=discordance_by_execution)


def union(rows, arms):
    hit = [r["sample_id"] for r in rows if any(r["methods"][a]["score"] for a in arms)]
    return dict(arms=arms, n=len(rows), hindsight_oracle_union=len(hit),
                hindsight_oracle_incorrect_ids=[r["sample_id"] for r in rows if r["sample_id"] not in hit])


def summarize(rows, arms):
    counts = {a: dict(correct=sum(r["methods"][a]["score"] for r in rows),
                      known_execution_failures=sum(r["methods"][a]["execution_failure"] for r in rows),
                      execution_status=dict(Counter(r["methods"][a]["execution_status"] for r in rows))) for a in arms}
    pairs = [compare(rows, a, b) for a,b in itertools.combinations(arms, 2)]
    single_unique = {a: [r["sample_id"] for r in rows if r["methods"][a]["score"] and
                         all(not r["methods"][b]["score"] for b in arms if b != a)] for a in arms}
    exact_answer_conflicts = []
    for r in rows:
        answers = defaultdict(list)
        for a in arms:
            pred = r["methods"][a]["prediction"]
            if pred:
                answers[pred].append(a)
        for answer, same in answers.items():
            if len(set(r["methods"][a]["score"] for a in same)) > 1:
                exact_answer_conflicts.append(dict(sample_id=r["sample_id"], answer=answer,
                                                  arms_scores={a:r["methods"][a]["score"] for a in same}))
    return dict(n=len(rows), physical_pdf_clusters=len(set(r["pdf_sha256"] for r in rows)), arms=counts,
                pairs=pairs, all_methods_oracle=union(rows, arms), unique_correct_to_one_method=single_unique,
                exact_identical_answer_label_conflicts=exact_answer_conflicts)


def joint160():
    public = keyed(read("/home/yzx/doct/artifacts/T047/public_cases.jsonl", "rows"))
    specs = [(a, f"research/results/T045/arms/{a}/results.jsonl", "research/results/T045/judgments.jsonl")
             for a in ["A_sd", "C_hybrid", "E_plain", "F_context"]]
    specs += [("C2_zero_bm25_fallback", "research/results/T046/results.jsonl", "research/results/T046/judgments.jsonl")]
    specs += [(a, f"research/results/T048/arms/{a}/results.jsonl", "research/results/T049/judgments.jsonl")
              for a in ["B_doclens", "D_docpilot"]]
    specs += [(a, f"research/results/T051/arms/{a}/results.jsonl", "research/results/T051/judgments.jsonl")
              for a in ["B_plain_arbitration", "C_condition_arbitration"]]
    methods = {}
    contracts = {}
    for a, generated_path, labels_path in specs:
        generated = keyed(read(generated_path,"rows"))
        labels = keyed([x for x in read(labels_path,"rows") if x["arm"] == a])
        assert generated.keys() == labels.keys() == public.keys()
        methods[a] = {}
        contracts[a] = dict(generation_path=generated_path, labels_path=labels_path,
                            judge_models=sorted(set(x["judge_model"] for x in labels.values())),
                            evaluator_sha256=sorted(set(x["evaluator_sha256"] for x in labels.values())),
                            add_notanswerable=sorted(set(x["add_notanswerable"] for x in labels.values())),
                            judge_temperature=sorted(set(x["judge_temperature"] for x in labels.values())),
                            judge_max_tokens=sorted(set(x["judge_max_tokens"] for x in labels.values())))
        for sid,g in generated.items():
            j,p = labels[sid],public[sid]
            assert g["pdf_sha256"] == j["pdf_sha256"] == p["pdf_sha256"]
            assert g["split"] == j["split"] == p["split"]
            assert g["predicted_answer"] == j["predicted_answer"]
            assert not j["unresolved_judge"] and j["score"] in (0,1)
            methods[a][sid] = dict(score=j["score"], prediction=g["predicted_answer"],
                                  execution_status=g["execution_status"], execution_failure=j["execution_failure"],
                                  pages_for_qa=g["pages_for_qa"], input_sha256=g["input_sha256"],
                                  generation_source=g.get("generation_source","original_T045"),
                                  generation_source_path=generated_path, judgment_source_path=labels_path,
                                  request_ids=g.get("request_ids"), trace_path=g.get("trace_path"))
    arms=list(methods)
    groups={x["sample_id"]:x["group"]for x in read("research/results/T045/judgments.jsonl","rows")}
    rows = [dict(sample_id=sid, split=p["split"], question=p["question"], doc_id=p["doc_id"], pdf_sha256=p["pdf_sha256"],
                 public_source_path="/home/yzx/doct/artifacts/T047/public_cases.jsonl",
                 group=groups[sid],
                 methods={a:methods[a][sid] for a in arms}) for sid,p in sorted(public.items()) if p["split"]=="formal"]
    assert len(rows)==160
    save_rows("joint160.jsonl", rows)
    save_joint_csv("joint160.csv",rows,arms)
    summary = summarize(rows,arms)
    summary["contracts"] = contracts
    summary["selected_unions"] = [union(rows,aa) for aa in [
        ["A_sd","C2_zero_bm25_fallback"], ["B_doclens","A_sd"], ["B_doclens","C2_zero_bm25_fallback"],
        ["B_doclens","A_sd","C2_zero_bm25_fallback"], ["B_doclens","B_plain_arbitration"],
        ["B_doclens","C_condition_arbitration"], ["B_doclens","B_plain_arbitration","C_condition_arbitration"]]]
    # Observable execution status only; retrospective inherited labels, no new grading.
    fallbacks=[]
    for primary in ["B_doclens","A_sd","C2_zero_bm25_fallback"]:
        for secondary in arms:
            if secondary==primary: continue
            switched=[r for r in rows if r["methods"][primary]["execution_failure"] and not r["methods"][secondary]["execution_failure"]]
            base=sum(r["methods"][primary]["score"] for r in rows)
            new=base+sum(r["methods"][secondary]["score"]-r["methods"][primary]["score"] for r in switched)
            fallbacks.append(dict(primary=primary,secondary=secondary,rule="Use secondary only when primary has a known execution failure and secondary does not.",
                                  selected_without_labels=True,retrospective_existing_label_correct=new,primary_correct=base,
                                  switched_ids=[r["sample_id"]for r in switched],
                                  rescued_ids=[r["sample_id"]for r in switched if r["methods"][secondary]["score"]]))
    summary["observable_execution_fallback_replays"] = fallbacks
    partitions={}
    for a in ["B_plain_arbitration","C_condition_arbitration"]:
        buckets=defaultdict(list)
        for r in rows:
            av,cv,ov=[r["methods"][aa]["score"]for aa in ["A_sd","C2_zero_bm25_fallback",a]]
            buckets[f"A{av}_C2{cv}_fusion{ov}"].append(r["sample_id"])
        partitions[a]={k:dict(n=len(v),sample_ids=v)for k,v in sorted(buckets.items())}
    summary["existing_actual_fusion_vs_candidate_union_partition"] = partitions
    pool_comparisons=[]
    for r in rows:
        base=r["methods"]["B_doclens"]
        if base["score"]:continue
        for a in ["A_sd","C2_zero_bm25_fallback"]:
            other=r["methods"][a]
            if not other["score"]:continue
            pool_comparisons.append(dict(sample_id=r["sample_id"],correct_alternative=a,
                doclens_execution_status=base["execution_status"],alternative_execution_status=other["execution_status"],
                doclens_recorded_QA_pages=base["pages_for_qa"],alternative_recorded_QA_pages=other["pages_for_qa"],
                alternative_pages_in_doclens=set(other["pages_for_qa"])<=set(base["pages_for_qa"]),
                alternative_pages_missing_from_doclens=sorted(set(other["pages_for_qa"])-set(base["pages_for_qa"])),
                note="Recorded physical-page sets only. Does not prove equivalent image/crop/OCR exposure or a causal retrieval/reader explanation."))
    summary["doclens_wrong_alternative_correct_page_set_comparison"]=pool_comparisons
    summary["by_annotation_group_descriptive_only_not_a_router"]={g:summarize([r for r in rows if r["group"]==g],arms)["arms"] for g in sorted(set(r["group"]for r in rows))}
    summary["limits"] = ["All are exposed development questions. No independent confirmation or SOTA claim.",
        "Oracle unions require hindsight knowledge of correctness and are not deployable method accuracies.",
        "Models share the 9B backbone but prompts, page pools, candidate counts, contexts, service settings and budgets differ.",
        "Standing labels are inherited unchanged, including documented ambiguities/source conflicts and exact-answer label conflicts.",
        "T051 fusions use A/C2 candidates and may synthesize a new answer; candidate oracle is not a global QA upper bound.",
        "Execution fallback recipes are retrospective descriptions of existing scored outputs, not independently validated new experiments.",
        "PDF SHA matching uses recorded public manifests/results, not a repeated full PDF/wire byte audit."]
    save("summary160.json",summary)
    save_rows("doclens_wrong_other_correct160.jsonl",[r for r in rows if not r["methods"]["B_doclens"]["score"] and any(r["methods"][a]["score"] for a in arms if a!="B_doclens")])
    return summary


def full1091():
    public=keyed(read("/home/yzx/doct/artifacts/T053/public_cases.jsonl","rows"))
    t053=keyed(read("research/results/T053/paired.json"))
    t029=keyed(read("research/results/T029_r2/judging_final/per_case_contributions.csv","csv"))
    manifest=read("research/results/T029/resource_manifest.json")
    s1=keyed(read("research/results/T029_r2/arms/r1/s1c0p0/results.jsonl","rows"))
    arms=["T029_s1c0p0","T053_fixed10","T053_visar10"]
    generated={a:keyed(read(f"research/results/T053/arms/{a}/results.jsonl","rows")) for a in ["fixed10","visar10"]}
    judged=read("research/results/T053/judgments.jsonl","rows")
    judged_by_key={(j["arm"],j["sample_id"]):j for j in judged}
    assert len(judged_by_key)==len(judged)==2182
    assert public.keys()==t053.keys()==t029.keys()==s1.keys()
    rows=[]
    for sid,p in sorted(public.items()):
        assert p["pdf_sha256"]==t053[sid]["pdf_sha256"]==manifest[p["pdf_path"]]
        assert p["input"]==s1[sid]["input"]
        assert int(float(t029[sid]["score:s1c0p0"])) in (0,1)
        methods={"T029_s1c0p0":dict(score=int(float(t029[sid]["score:s1c0p0"])), prediction=s1[sid]["predicted_answer"],
                                   execution_status=s1[sid]["execution_status"],execution_failure=s1[sid]["execution_status"]!="success",
                                   pages_for_qa=s1[sid]["pages_for_qa"],generation_source_path="research/results/T029_r2/arms/r1/s1c0p0/results.jsonl",
                                   judgment_source_path="research/results/T029_r2/judging_final/per_case_contributions.csv")}
        for a in ["fixed10","visar10"]:
            g=generated[a][sid]
            j=judged_by_key[a,sid]
            assert g["pdf_sha256"]==p["pdf_sha256"] and g["input"]==p["input"]
            assert j["score"]==t053[sid][a] and not j["unresolved_judge"] and j["predicted_answer"]==g["predicted_answer"]
            assert j["execution_failure"]==(g["execution_status"]!="success")
            methods["T053_"+a]=dict(score=t053[sid][a],prediction=g["predicted_answer"],execution_status=g["execution_status"],
                                    execution_failure=g["execution_status"]!="success",pages_for_qa=g["pages_for_qa"],
                                    generation_source_path=f"research/results/T053/arms/{a}/results.jsonl",judgment_source_path="research/results/T053/paired.json")
        rows.append(dict(sample_id=sid,doc_id=p["input"]["doc_id"],
                         question_sha256=hashlib.sha256(p["input"]["question"].encode()).hexdigest(),
                         public_source_path="/home/yzx/doct/artifacts/T053/public_cases.jsonl",
                         pdf_sha256=p["pdf_sha256"],methods=methods))
    assert len(rows)==1091
    save_rows("joint1091.jsonl",rows)
    summary=summarize(rows,arms)
    summary["limits"]=["Cross-experiment descriptive complementarity, not a contemporaneous equal-budget causal contrast.",
                       "T029 uses 131072 context and its SD/summary reader; T053 uses 65536 context/32-image service and fixed/ViSAR retrieval.",
                       "PDF hashes match the T029 resource manifest and T053 public case/result records; no source PDF bytes are reread.",
                       "T029 scores are the published final audited per-case CSV, not an earlier interrupted judgment stream.",
                       "All questions are exposed development data; oracle unions are hindsight only."]
    summary["execution_status_failure_rule"]="non-success (crosschecked against reported counts)"
    summary["recorded_judge_contracts"]=[json.loads(s)for s in sorted(set(json.dumps(j["contract"],sort_keys=True)for j in judged))]
    save("summary1091.json",summary)
    return summary


def t057():
    source=read("research/results/T057/paired.json")
    judged=read("research/results/T057/judgments.jsonl","rows")
    judged_by_key={(j["arm"],j["sample_id"]):j for j in judged}
    assert len(judged_by_key)==len(judged)==78
    rows=[]
    for p in source["cases"]:
        if p["split"]!="formal":continue
        for a in ["A","B","L"]:
            j=judged_by_key[a,p["sample_id"]]
            assert j["score"]==p["scores"][a] and not j["unresolved_judge"] and j["predicted_answer"]==p["predictions"][a]
            assert j["execution_failure"]==(p["execution_status"][a]!="success")
        rows.append(dict(sample_id=p["sample_id"],pdf_sha256=p["pdf_sha256"],methods={a:dict(score=p["scores"][a],
                         prediction=p["predictions"][a],execution_status=p["execution_status"][a],
                         execution_failure=p["execution_status"][a]!="success")for a in ["A","B","L"]}))
    summary=summarize(rows,["A","B","L"])
    summary["recorded_judge_contracts"]=[json.loads(s)for s in sorted(set(json.dumps(j["contract"],sort_keys=True)for j in judged))]
    summary["limits"]=["Formal 24 distinct PDFs in T057 only; do not pool with the 160 or 1091 cohorts.",
                       "A/B share top5, L uses a larger/different candidate pool and more sampling.",
                       "The only A-correct/L-wrong item mmlb-0381 has documented source-reference conflict and V2 correction to seven quizzes. Standing labels are unchanged.",
                       "No uniquely useful AgenticOCR B correct label beyond A/L was observed in this cohort."]
    save("summary057.json",summary)
    return summary


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    a=joint160();b=full1091();c=t057()
    # Bind the published report/configuration receipts used to interpret scope.
    plans={t:read(f"research/results/{t}/plan.json")for t in ["T029","T045","T051","T053","T057"]}
    judge_contract={**plans["T029"]["config"]["judge"],"evaluator_sha256":plans["T029"]["config"]["evaluator_sha256"]}
    assert b["recorded_judge_contracts"]==c["recorded_judge_contracts"]==[judge_contract]
    def raw_binding(path):
        p=ROOT/path;raw=p.read_bytes()
        INPUTS[str(p)]={"sha256":hashlib.sha256(raw).hexdigest(),"bytes":len(raw)}
    for t in ["T029","T045","T046","T048","T049","T053","T057"]:
        raw_binding(f"research/reports/{t}_report.md")
    audit=read("research/results/T029_r2/judging_final/final_audit.json")
    assert audit["passed"]
    provenance=dict(
        model_and_judge="Qwen3.5-9B and standing gpt-6-luna / unchanged evaluator; inherited labels",
        formal160=dict(n=160,pdf_clusters=69,plan_paths=[f"research/results/{t}/plan.json"for t in ["T045","T051"]],
                       context_tokens={t:plans[t]["context_tokens"]for t in ["T045","T051"]},
                       T051_service_configuration_difference=plans["T051"]["service_configuration_difference"],
                       controls="All nine outputs matched by sample ID, PDF SHA, split, final prediction and recorded standing-judge contract."),
        full1091=dict(n=1091,pdf_clusters=132,T029_config=plans["T029"]["config"],
                      T053_service_identity=plans["T053"].get("service_identity"),
                      T053_generation=plans["T053"].get("generation"),
                      source_identity="Exact question/doc_id matching plus T029 resource-manifest PDF SHA equals T053 public/result SHA.",
                      published_final_T029_audit_passed=audit["passed"]),
        T057=dict(n=24,distinct_pdf=True,plan_path="research/results/T057/plan.json"),
        no_new_accuracy_judgments=True,no_models_or_APIs=True,no_raw_reference_answers_exported=True,
        limitations="Recorded identities and prior audit receipts were checked; large images/PDF/wire bytes were not redundantly reread.")
    save("provenance.json",provenance)
    assert {k:v["correct"]for k,v in a["arms"].items()}==dict(A_sd=90,C_hybrid=86,E_plain=70,F_context=73,C2_zero_bm25_fallback=92,B_doclens=112,D_docpilot=54,B_plain_arbitration=103,C_condition_arbitration=108)
    assert {k:v["correct"]for k,v in b["arms"].items()}==dict(T029_s1c0p0=661,T053_fixed10=671,T053_visar10=591)
    assert {k:v["known_execution_failures"]for k,v in b["arms"].items()}==dict(T029_s1c0p0=75,T053_fixed10=88,T053_visar10=193)
    save("input_manifest.json",dict(script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
         inputs=INPUTS, scope="CPU metadata/result replay; no APIs/models/new grading; public questions plus inherited labels",
         recompute="python3 scripts/t058_complementarity.py"))
    print(json.dumps(dict(n160=a["n"],counts160={k:v["correct"]for k,v in a["arms"].items()},
                          unions160=[dict(arms=x["arms"],hindsight_oracle_union=x["hindsight_oracle_union"])for x in a["selected_unions"]],
                          n1091=b["n"],counts1091={k:v["correct"]for k,v in b["arms"].items()},
                          union1091=b["all_methods_oracle"]["hindsight_oracle_union"],
                          pairs1091=[{k:v for k,v in p.items()if k not in ["win_ids","loss_ids","discordance_by_execution"]}for p in b["pairs"]],
                          t057_union=c["all_methods_oracle"]["hindsight_oracle_union"]),ensure_ascii=False))


if __name__=="__main__":main()
