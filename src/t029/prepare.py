"""Freeze every original benchmark identity and all controlled T029 inputs.

Preparation reads resources and historical traces only. It never calls a model
or changes a fixed result. Missing old exposures are explicitly recovered by
the independent resource inventory, never replaced by the local candidate set.
"""
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import itertools
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T029"
ART = Path("/home/yzx/doct/artifacts")
SHARED_DOCS = {"README.md", "research/STATUS.md", "research/USER_DIRECTIVES.md",
               "research/reports/EXPERIMENT_REVIEW.md"}
SD_ARMS = [f"s{s}c{c}p{p}" for s, c, p in itertools.product((0, 1), repeat=3)]
BRIDGE_ARMS = [f"c{c}n{n}o{o}q{q}" for c, n, o, q in itertools.product((0, 1), repeat=4)
               if (n, o, q) != (0, 0, 0)]
QA_ARMS = [f"qa_t{t}i{i}a{a}" for t, i, a in itertools.product((0, 1), repeat=3)
           if (t, i, a) not in ((0, 0, 0), (1, 1, 1))]
ARMS = SD_ARMS + BRIDGE_ARMS + ["docmemo_native"] + QA_ARMS
REPEATED_ARMS = ["s0c0p0", "s1c1p0", "s1c1p1", "docmemo_native"]


@lru_cache(maxsize=None)
def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line]


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def rank(case, purpose="order"):
    return hashlib.sha256(("T029-20261022|"+purpose+"|"+case["sample_id"]+"|"+
                           case["input"]["doc_id"]).encode()).hexdigest()


def cubes():
    sd = {f"{s}{c}{p}": f"s{s}c{c}p{p}" for s,c,p in itertools.product((0,1), repeat=3)}
    dm = {f"{c}{n}{o}{q}": (f"s1c{c}p1" if (n,o,q)==(0,0,0) else f"c{c}n{n}o{o}q{q}")
          for c,n,o,q in itertools.product((0,1), repeat=4)}
    qa = {f"{t}{i}{a}": ("c0n1o1q0" if (t,i,a)==(0,0,0) else "c0n1o1q1" if (t,i,a)==(1,1,1)
                          else f"qa_t{t}i{i}a{a}") for t,i,a in itertools.product((0,1), repeat=3)}
    return dict(SCP=dict(factors=["S","C","P"], cells=sd),
                CNOQ=dict(factors=["C","N","O","Q"], cells=dm),
                TIA=dict(factors=["T","I","A"], cells=qa,
                         condition="C0 N1 O1; same actually generated navigation and selected pages"))


def snapshot():
    paths = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    tracked = {p: sha(ROOT/p) for p in paths if p and p not in SHARED_DOCS and not p.startswith("src/t029/")
               and not p.startswith("research/results/T029/") and (ROOT/p).is_file()}
    others = subprocess.check_output(["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=ROOT).decode().split("\0")
    untracked = {p: sha(ROOT/p) for p in others if p and not p.startswith(("src/t029/", "research/results/T029/", "research/protocols/T029", "research/reports/T029"))
                 and (ROOT/p).is_file()}
    save(OUT/"baseline_snapshot.json", dict(tracked_files=tracked, original_untracked_files=untracked,
         excluded_shared_documents=sorted(SHARED_DOCS), git_head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()))


def initialize():
    if (OUT/"plan.json").exists():
        raise RuntimeError("The T029 plan is immutable")
    OUT.mkdir(parents=True, exist_ok=True)
    inventory_path = OUT/"docmemo_resources.json"
    inventory = json.loads(inventory_path.read_text())
    source = rows(ROOT/"research/results/T021/cohort.jsonl")
    assert len(source)==1091 and len({r["sample_id"] for r in source})==1091
    originals, scores = {}, {}
    resources = {str(inventory_path):sha(inventory_path)}
    for method in ("sd","sdp","docmemo"):
        base=ROOT/f"research/results/T021/revision_v2/formal/{method}"
        originals[method]={r["sample_id"]:r for r in rows(base/"results.jsonl")}
        scores[method]={r["sample_id"]:int(r["score"]==1) for r in rows(base/"scores.jsonl")}
        for name in ("results.jsonl","scores.jsonl"):
            resources[str(base/name)]=sha(base/name)
    assert set(inventory["cases"])=={r["sample_id"] for r in source}
    summary_dirs={"0":str(ART/"SimpleDoc/outputs/qwen35_9b/summaries"),
                  "1":str(ART/"mmlb/qwen35_9b/summaries")}
    caches={"0":{},"1":{}}; result=[]; provenance=[]
    assignments={}
    # Metadata/hash balance each answerability/evidence-count stratum. No
    # historical outcome enters this allocation or execution order.
    counts=Counter()
    for group in sorted({r["group"] for r in source}):
        selected=sorted((r for r in source if r["group"]==group), key=lambda r:rank(r,"gpu"))
        for row in selected:
            gpu=min((1,2), key=lambda g:(counts[g],g)); counts[gpu]+=1; assignments[row["sample_id"]]=gpu
    ordered=sorted(source,key=rank)
    cross_ids={r["sample_id"] for r in sorted(source,key=lambda r:rank(r,"cross_gpu"))[:32]}
    same_ids={r["sample_id"] for r in sorted(source,key=lambda r:rank(r,"same_gpu")) if r["sample_id"] not in cross_ids}
    same_ids=set(sorted(same_ids,key=lambda sid:rank(next(r for r in source if r["sample_id"]==sid),"same_gpu"))[:16])
    for row in ordered:
        sid=row["sample_id"]; dm=inventory["cases"][sid]
        public={k:row["input"][k] for k in ("doc_id","question")}
        assert dm["doc_id"]==public["doc_id"] and dm["question"]==public["question"]
        cache_key=hashlib.sha1((public["doc_id"]+"\n"+public["question"]).encode()).hexdigest()
        pages={}
        for level,method in (("0","sd"),("1","sdp")):
            old=originals[method][sid]; path=Path(old["trace_path"])
            assert sha(path)==old["trace_sha256"]
            resources[str(path.resolve())]=sha(path)
            if old.get("candidates"):
                pages[level]=[int(v) for v in old["candidates"][0]["candidates"]]
                origin="T021 original first exposed candidates"
            else:
                assert sid=="mmlb-0561" and level=="0" and dm.get("c0_fallback")
                pages[level]=list(dm["c0_fallback"]["candidate_pages"])
                origin=dm["c0_fallback"]["source"]
            value=dict(doc_id=public["doc_id"],question=public["question"],top_pages=pages[level])
            assert cache_key not in caches[level] or caches[level][cache_key]==value
            caches[level][cache_key]=value
            provenance.append(dict(sample_id=sid,method=method,candidate_pages=pages[level],source=origin,
                                   original_trace_path=str(path),original_trace_sha256=sha(path)))
            summary=Path(summary_dirs[level])/(public["doc_id"]+".json")
            resources[str(summary.resolve())]=sha(summary)
        pdf=ROOT/"data/MMLongBench/documents"/public["doc_id"]
        resources[str(pdf.resolve())]=sha(pdf)
        txt=ROOT/"data/MMLongBench/text_doc"/public["doc_id"].replace(".pdf",".txt")
        if txt.exists():resources[str(txt.resolve())]=sha(txt)
        memory=Path(dm["doc_memory_path"])
        assert sha(memory)==dm["doc_memory_sha256"]
        resources[str(memory.resolve())]=sha(memory)
        assert set(dm["candidate_pages"])==set(pages["0"])
        reps=[1]; replica_arms={"1":ARMS}
        if sid in cross_ids:reps.append(2);replica_arms["2"]=REPEATED_ARMS
        if sid in same_ids:reps.append(3);replica_arms["3"]=REPEATED_ARMS
        result.append(dict(sample_id=sid,dataset_index=row["dataset_index"],group=row["group"],input=public,
            analysis_input=row["input"],historical_scores={method:scores[method][sid] for method in scores},
            candidate_pages_by_level=pages,candidate_sets_differ=set(pages["0"])!=set(pages["1"]),
            docmemo_candidate_pages=dm["candidate_pages"],docmemo_colqwen_scores=dm["colqwen_scores"],
            doc_memory_path=str(memory),doc_memory_sha256=sha(memory),gpu_assignment=assignments[sid],
            replicas=reps,replica_arms=replica_arms,execution_hash=rank(row)))
    cache_paths={}
    for level,name in (("0","official_actual_candidates.json"),("1","local_actual_candidates.json")):
        path=OUT/name;save(path,dict(entries=caches[level],provenance="Frozen original exposures; missing0561 explicitly bound to original DocMemo score vector"))
        resources[str(path)]=sha(path);cache_paths[level]=str(path)
    (OUT/"cohort.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in result))
    save(OUT/"candidate_provenance.json",provenance)
    for name in ("cohort.jsonl","candidate_provenance.json"):
        resources[str(OUT/name)]=sha(OUT/name)
    config=dict(endpoints_by_gpu={"1":"http://127.0.0.1:8051/v1","2":"http://127.0.0.1:8052/v1"},
        model="docmemo-model",max_tokens=16384,seed_base=20261029,seed_stride=0,repeats=[1,2,3],
        summary_dirs_by_level=summary_dirs,candidate_cache_paths_by_level=cache_paths,
        artifact_dir=str(ART/"T029"),max_physical_calls=40000,new_judge_limit=32000,max_new_judge_requests=32000,
        max_iter=2,max_rounds=2,max_call_retries=1,native_thinking=False,context=131072,workers_per_gpu=4,
        single_gpu_seconds=172800,retrieval_prompt="prompts/page_retrieval_prompt.txt",
        qa_prompt="prompts/doc_qa_prompt.txt",docmemo_source=str(ART/"DocMemo"),
        docmemo_resources=str(inventory_path),canonical_png=True,
        image_policy="Lossless canonical RGB PNG; preserve decoded pixels and geometry, record original/canonical/pixel hashes; no cross-replica or cross-GPU response reuse",
        judge=dict(model="gpt-6-luna",max_tokens=512,temperature=0,add_notanswerable=True),
        evaluator_sha256=sha(ROOT/"evaluation/evaluate_responses.py"))
    expected=sum(len(arms) for case in result for arms in case["replica_arms"].values())
    assert len(ARMS)==29 and expected==31831
    # Four predeclared smoke identities, two on each card, all29 arms. They
    # stay in the full denominator and are not selected by new scores.
    smoke=[next(c["sample_id"] for c in result if c["gpu_assignment"]==gpu and c["group"]==group)
           for gpu,group in ((1,"single"),(1,"multi"),(2,"NA"),(2,"unannotated"))]
    plan=dict(version="T029_full1091_attribution_v1",created_utc=datetime.now(timezone.utc).isoformat(),
        config=config,arms=ARMS,cubes=cubes(),cases=result,cohort_sha256=sha(OUT/"cohort.jsonl"),expected_jobs=expected,
        expected_primary_jobs=31639,smoke_ids=smoke,cross_gpu_repeat_ids=sorted(cross_ids),same_gpu_repeat_ids=sorted(same_ids),
        key_endpoints=REPEATED_ARMS,no_new_methods=True,old_fixed_baselines_preserved=True,
        analysis=dict(primary_replica=1,bootstrap_repetitions=20000,bootstrap_seed=20261029,
            primary_pairs={"work_minus_SD":["s1c1p0","s0c0p0"],"work_minus_DocMemo":["s1c1p0","docmemo_native"]},
            primary_family="Two paired superiority contrasts; report95%pointwise and97.5%Bonferroni intervals, Holm adjusted McNemar p; all cube terms exploratory pointwise95%",
            secondary_pairs={"historical_like_minus_SD":["s1c1p1","s0c0p0"],"historical_like_minus_DocMemo":["s1c1p1","docmemo_native"],
                "DocMemo_native_minus_commonC0":["docmemo_native","c0n1o1q1"],"cap_given_local":["s1c1p1","s1c1p0"]},
            interpretation="New contemporaneous full-benchmark effects; report old scores and old/new agreement separately. TIA identifies only the predeclared C0N1O1 QA background; no novel method or cross-dataset generalization claim.",
            mechanism_selection="After complete scoring, first12 answerable primary score-discordant by frozen metadata execution order; include both directions and old labels unchanged"))
    save(OUT/"plan.json",plan);save(OUT/"resource_manifest.json",resources);snapshot()
    print(json.dumps(dict(cases=1091,arms=len(ARMS),expected_jobs=expected,smoke_ids=smoke,gpu_counts=dict(counts),plan_sha256=sha(OUT/"plan.json"))))


def freeze():
    if (OUT/"freeze.json").exists():raise RuntimeError("Generation source freeze already exists")
    if (OUT/"physical_requests.jsonl").exists():
        raise RuntimeError("Cannot freeze or update resources after generation starts")
    # The independent inventory may add old-wire oracle evidence while source
    # preparation runs. Bind its final bytes only after checking every actual
    # generation input remains exactly the already frozen plan/cohort value.
    inventory_path=OUT/"docmemo_resources.json"
    inventory=json.loads(inventory_path.read_text())
    plan=json.loads((OUT/"plan.json").read_text())
    for case in plan["cases"]:
        old=inventory["cases"][case["sample_id"]]
        assert case["docmemo_candidate_pages"]==old["candidate_pages"]
        assert case["docmemo_colqwen_scores"]==old["colqwen_scores"]
        assert case["doc_memory_path"]==old["doc_memory_path"]
        assert case["doc_memory_sha256"]==old["doc_memory_sha256"]
        if case["sample_id"]=="mmlb-0561":
            assert case["candidate_pages_by_level"]["0"]==old["c0_fallback"]["candidate_pages"]
    sources=[ROOT/name for name in (
        "src/t029/__init__.py","src/t029/prepare.py","src/t029/runner.py","src/t029/runtime.py","src/t029/bridge.py",
        "src/t021/baselines.py","src/t021/response.py","src/t021/prepare.py","src/t021_revision/response.py","src/t018/runtime.py",
        "agent/retriever_agent.py","agent/reasoning_agent.py","pipeline/groupchat_controller.py",
        "modules/step02_page_retrieval.py","modules/step03_target_page_qa.py","utils/openai_helper.py",
        "prompts/page_retrieval_prompt.txt","prompts/doc_qa_prompt.txt","evaluation/evaluate_responses.py",
        "research/protocols/T029_full_attribution.md")]
    for name in ("agent/retriever_agent.py","agent/reasoning_agent.py","agent/page_memory.py","modules/page_retrieval.py",
                 "modules/document_qa.py","utils/pdf.py","utils/api.py","prompts/page_retrieval_prompt.txt","prompts/doc_qa_prompt.txt"):
        sources.append(ART/"DocMemo"/name)
    resources=json.loads((OUT/"resource_manifest.json").read_text())
    prior_inventory_hash=resources[str(inventory_path)]
    resources[str(inventory_path)]=sha(inventory_path)
    finalization=OUT/"pre_generation_resource_finalization.json"
    save(finalization,dict(previous_inventory_sha256=prior_inventory_hash,
        final_inventory_sha256=sha(inventory_path),plan_sha256=sha(OUT/"plan.json"),
        actual_generation_fields_unchanged_cases=len(plan["cases"]),new_generation_calls=0,
        reason="Independent inventory added old-wire QA/source oracle metadata before first generation; all candidate, score and memory inputs compared to the immutable plan."))
    resources[str(finalization)]=sha(finalization)
    save(OUT/"resource_manifest.json",resources)
    for name in ("research/results/T021/server.json","research/results/T021/run_freeze.json","research/results/T023/grade_probes.json"):
        path=ROOT/name
        if path.exists():resources[str(path.resolve())]=sha(path)
    save(OUT/"freeze.json",dict(version="T029_generation_freeze_v1",plan_sha256=sha(OUT/"plan.json"),
        cohort_sha256=sha(OUT/"cohort.jsonl"),sources={str(p):sha(p) for p in sources},resources=resources,
        note="Frozen before first generation. Grade/stat sources get a separate freeze before the first judge call. Old fixed results are retained; all principal model generation is fresh."))
    print(json.dumps(dict(frozen=True,plan_sha256=sha(OUT/"plan.json"),sources=len(sources),resources=len(resources))))


if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("action",choices=["initialize","freeze"])
    (initialize if p.parse_args().action=="initialize" else freeze)()
