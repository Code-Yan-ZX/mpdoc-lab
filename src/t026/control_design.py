"""Read-only audit of the T023/T024 controls against frozen T021-v2.

Only old files are read. No third-party package, model client, encoder, judge,
PDF renderer, or GPU is imported or invoked. The sole output is a new T026 JSON.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import gzip
import hashlib
import json
import math
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T026/control_design_audit.json"
INPUTS = {}
CHECKS = Counter()


def check(value, label):
    CHECKS[label] += 1
    if not value:
        raise AssertionError(label)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def bind(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    data = path.read_bytes()
    actual = sha(data)
    if str(path) in INPUTS:
        check(INPUTS[str(path)] == actual, "repeated input unchanged")
    INPUTS[str(path)] = actual
    return data


def read(path):
    return json.loads(bind(path))


def rows(path):
    return [json.loads(line) for line in bind(path).decode().splitlines() if line.strip()]


def canonical(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":")).encode())


def index(data):
    found = {r["sample_id"]: r for r in data}
    check(len(found) == len(data), "unique case identities")
    return found


def pairing(ids, first, second):
    ids = list(ids)
    wins = [sid for sid in ids if first[sid] > second[sid]]
    losses = [sid for sid in ids if first[sid] < second[sid]]
    ndisc = len(wins) + len(losses)
    p = min(1., 2 * sum(math.comb(ndisc, i) for i in range(min(len(wins), len(losses)) + 1)) / 2**ndisc) if ndisc else 1.
    return dict(n=len(ids), first_correct=sum(first[sid] for sid in ids),
                second_correct=sum(second[sid] for sid in ids), wins=len(wins),
                losses=len(losses), both_correct=sum(first[s] == second[s] == 1 for s in ids),
                both_wrong=sum(first[s] == second[s] == 0 for s in ids),
                net=len(wins)-len(losses), exact_mcnemar_p=p,
                win_ids=wins, loss_ids=losses)


def wire(event, kind):
    stored = bind(event[kind + "_path"])
    if kind + "_stored_sha256" in event:
        check(sha(stored) == event[kind + "_stored_sha256"], "stored wire hash")
    raw = gzip.decompress(stored)
    check(sha(raw) == event[kind + "_sha256"], "uncompressed wire hash")
    return json.loads(raw)


def clear_summary(payload):
    result = copy.deepcopy(payload)
    found = 0
    for message in result["messages"]:
        if isinstance(message.get("content"), str):
            content, n = re.subn(r"<page_summaries>.*?</page_summaries>",
                                  "<page_summaries>BOUNDARY</page_summaries>",
                                  message["content"], flags=re.S)
            found += n
            message["content"] = content
    check(found == 1, "one navigation summary region")
    return result


def load_arm(task, arm, cohort):
    base = Path("research/results") / task
    results = index(rows(base / "arms" / arm / "results.jsonl"))
    scores_all = rows(base / "judgments.jsonl")
    scores = index([r for r in scores_all if r["arm"] == arm])
    events = rows(base / "arms" / arm / "requests.jsonl")
    check(set(results) == set(scores) == set(cohort), "pilot complete membership")
    starts = defaultdict(dict)
    ends = {}
    for event in events:
        if event["event"] == "start":
            sid, stage = event["sample_id"], event["stage"]
            check(stage not in starts[sid], "one physical attempt per pilot stage")
            starts[sid][stage] = event
        elif event["event"] == "end":
            check(event["request_id"] not in ends, "unique physical end")
            ends[event["request_id"]] = event
    processed = {}
    for sid, case in cohort.items():
        result, score = results[sid], scores[sid]
        check(result["input"] == case["input"], "pilot original input")
        check(score["predicted_answer"] == result["predicted_answer"] and
              score["execution_status"] == result["execution_status"] and
              score["score"] in (0, 1) and not score["unresolved_judge"], "frozen pilot score binding")
        trace_data = bind(result["trace_path"])
        check(sha(trace_data) == result["trace_sha256"], "pilot trace hash")
        trace = json.loads(trace_data)
        check(set(starts[sid]) == {"retrieval", "qa"}, "pilot two-stage valid prefix")
        record = {"result": result, "score": score["score"], "requests": {}, "responses": {},
                  "request_ids": {}, "trace": trace}
        for stage, event in starts[sid].items():
            check(event["request_id"] in ends, "physical request settled")
            request, response = wire(event, "request"), wire(ends[event["request_id"]], "response")
            check(request.get("seed") == 20261022 + case["dataset_index"], "explicit paired pilot seed")
            check(request["max_tokens"] == 16384 and request["chat_template_kwargs"]["enable_thinking"] is False,
                  "pilot common output/thinking budget")
            record["requests"][stage] = request
            record["responses"][stage] = [c["message"].get("content") for c in response["choices"]]
            record["request_ids"][stage] = event["request_id"]
        processed[sid] = record
    check(len(ends) == 160, "160 settled calls per arm")
    return processed


def compare_arms(first, second, ids):
    details = []
    for sid in ids:
        a, b = first[sid], second[sid]
        ar, br = a["result"], b["result"]
        equality = dict(
            same_candidate_set=set(ar["candidate_pages"]) == set(br["candidate_pages"]),
            same_navigation_request=canonical(a["requests"]["retrieval"]) == canonical(b["requests"]["retrieval"]),
            same_navigation_request_outside_summaries=canonical(clear_summary(a["requests"]["retrieval"])) == canonical(clear_summary(b["requests"]["retrieval"])),
            same_navigation_output=a["responses"]["retrieval"] == b["responses"]["retrieval"],
            same_qa_pages=set(ar["pages_for_qa"]) == set(br["pages_for_qa"]),
            same_qa_page_order=ar["pages_for_qa"] == br["pages_for_qa"],
            same_qa_request=canonical(a["requests"]["qa"]) == canonical(b["requests"]["qa"]),
            same_qa_output=a["responses"]["qa"] == b["responses"]["qa"],
            same_final_answer=ar["predicted_answer"] == br["predicted_answer"],
            same_score=a["score"] == b["score"],
        )
        details.append(dict(sample_id=sid, first_score=a["score"], second_score=b["score"],
                            first_execution_status=ar["execution_status"], second_execution_status=br["execution_status"],
                            **equality,
                            navigation_request_sha256=[canonical(v["requests"]["retrieval"]) for v in (a, b)],
                            qa_request_sha256=[canonical(v["requests"]["qa"]) for v in (a, b)]))
    fields = list(equality)
    def summarize(subset):
        return dict(n=len(subset), equality_counts={f: sum(r[f] for r in subset) for f in fields},
                    same_navigation_input_discordant_scores=[r["sample_id"] for r in subset if r["same_navigation_request"] and not r["same_score"]],
                    same_qa_input_discordant_scores=[r["sample_id"] for r in subset if r["same_qa_request"] and not r["same_score"]],
                    first_correct=sum(r["first_score"] for r in subset), second_correct=sum(r["second_score"] for r in subset))
    return dict(all=summarize(details),
                same_candidates=summarize([r for r in details if r["same_candidate_set"]]),
                different_candidates=summarize([r for r in details if not r["same_candidate_set"]]), details=details)


def server_scope():
    """Record server configuration and client request overlap, not actual batching."""
    records = {"T021": read("research/results/T021/server.json")}
    for task in ("T023", "T024"):
        sessions = rows(f"research/results/{task}/server_sessions.jsonl")
        check(len(sessions) == 1, "one generation server per pilot")
        records[task] = sessions[0]
        bind(f"research/results/{task}/executed_commands.json")
    bind("src/t021/run.py")
    bind("research/results/T021/executed_commands.jsonl")
    def no_port(command):
        command = list(command)
        position = command.index("--port")
        command[position+1] = "PORT"
        return command
    check(no_port(records["T021"]["command"]) == no_port(records["T023"]["command"]) == no_port(records["T024"]["command"]), "server CLI identical except port")
    traffic = {}
    for task in ("T021", "T023", "T024"):
        ledger_paths = ([f"research/results/T021/formal/{m}/requests.jsonl" for m in ("sd","sdp","docmemo","doclens")]
                        if task == "T021" else [f"research/results/{task}/arms/{a}/requests.jsonl" for a in (("local","official") if task == "T023" else ("cached","online"))])
        endpoints, labels, boundaries = Counter(), Counter(), []
        per_endpoint = defaultdict(list)
        per_endpoint_labels = defaultdict(Counter)
        for path in ledger_paths:
            events = rows(path)
            starts = {e["request_id"]:e for e in events if e["event"] == "start"}
            ends = {e["request_id"]:e for e in events if e["event"] == "end"}
            check(set(starts) == set(ends), "server traffic settled identities")
            for request_id, event in starts.items():
                endpoints[event["url"]] += 1
                labels[event.get("arm", event.get("method"))] += 1
                begin = event["started_unix"]
                end = begin + ends[request_id]["elapsed_seconds"]
                boundaries.extend(((begin, 1), (end, -1)))
                per_endpoint[event["url"]].extend(((begin, 1), (end, -1)))
                per_endpoint_labels[event["url"]][event.get("arm", event.get("method"))] += 1
        active = peak = 0
        for _, delta in sorted(boundaries):
            active += delta
            peak = max(peak, active)
        check(active == 0, "server request overlap sweep balanced")
        endpoint_traffic = {}
        for endpoint, events in per_endpoint.items():
            active = endpoint_peak = 0
            for _, delta in sorted(events):
                active += delta
                endpoint_peak = max(endpoint_peak, active)
            check(active == 0, "per-endpoint request overlap sweep balanced")
            endpoint_traffic[endpoint] = dict(peak_client_request_overlap=endpoint_peak,
                                             request_labels=dict(per_endpoint_labels[endpoint]))
        traffic[task] = dict(endpoints=dict(endpoints), request_labels=dict(labels),
                             peak_client_request_overlap_across_all_endpoints=peak,
                             per_endpoint=endpoint_traffic)
    return dict(servers={task:{k:r[k] for k in ("gpu","port","command")} for task,r in records.items()},
                traffic=traffic, server_cli_equal_except_port=True,
                generation_driver={"T021":"one sequential worker per method, four different methods launched concurrently",
                                   "T023":"two paired-case smoke workers, then four mixed arm/case workers",
                                   "T024":"two paired-case smoke workers, then four mixed arm/case workers"},
                limitation="Client intervals are not actual vLLM scheduling/batch logs. Different request mixtures, arrivals, services and GPUs are observed; their causal contribution to output variation is not identifiable from these records. The later8045 traffic is exclusively DocMemo; both compared SD/SDP methods remain on8044.")


def main():
    bind(Path(__file__))
    for p in ("research/protocols/T023_summary_source.md", "research/protocols/T024_candidate_source.md",
              "research/protocols/T024_environment_correction.md", "src/t023/prepare.py",
              "src/t023/prefix_check.py", "research/results/T023/prefix_check.json",
              "research/results/T023/freeze.json", "research/results/T024/freeze.json"):
        bind(p)
    original = index(rows("research/results/T021/cohort.jsonl"))
    pilot = index(rows("research/results/T023/cohort.jsonl"))
    plan23 = read("research/results/T023/plan.json")
    plan24 = read("research/results/T024/plan.json")
    check(list(pilot) == [r["sample_id"] for r in plan23["cases"]] == [r["sample_id"] for r in plan24["cases"]], "same 80 members and order")
    check(len(pilot) == len({c["input"]["doc_id"] for c in pilot.values()}) == 80, "one question per document")
    check(Counter(c["group"] for c in pilot.values()) == {"single":35, "multi":25, "NA":20}, "preregistered strata")
    priority = lambda r: sha(("T023-summary-source-20261022|" + r["sample_id"]).encode())
    selected, docs = [], set()
    for group, count in (("multi",25),("NA",20),("single",35)):
        taken = 0
        for row in sorted((r for r in original.values() if r["group"] == group and r["input"]["doc_id"] not in plan23["selection"]["excluded_pdf_identity_anomalies"]), key=priority):
            if row["input"]["doc_id"] in docs:
                continue
            selected.append(row); docs.add(row["input"]["doc_id"]); taken += 1
            if taken == count:
                break
        check(taken == count, "metadata-only sample reconstruction")
    selected.sort(key=priority)
    check([r["sample_id"] for r in selected] == list(pilot), "exact original hash selection reproduced")
    scores, baseline_results = {}, {}
    for method in ("sd", "sdp"):
        sr = index(rows(f"research/results/T021/revision_v2/formal/{method}/scores.jsonl"))
        rr = index(rows(f"research/results/T021/revision_v2/formal/{method}/results.jsonl"))
        check(set(sr) == set(rr) == set(original), "all1091 old score identities")
        scores[method] = {sid: r["score"] for sid, r in sr.items()}
        baseline_results[method] = rr
        for sid in original:
            check(sr[sid]["predicted_answer"] == rr[sid]["predicted_answer"] and sr[sid]["execution_status"] == rr[sid]["execution_status"], "old final score binding")
        for sid in pilot:
            check(pilot[sid]["baseline_scores"][method] == scores[method][sid], "pilot original scores unchanged")
    doc_inventory = read("research/results/T025/summary_resource_audit.json")["global_existing_resource_inventory"]["sd"]["documents"]
    page_counts = {r["doc_id"]: r["page_count"] for r in doc_inventory}
    check(set(page_counts) == {c["input"]["doc_id"] for c in original.values()}, "all135 documents page inventory")
    cp = index(rows("research/results/T024/candidate_provenance.jsonl"))
    check(set(cp) == set(pilot), "candidate provenance complete")
    group_ids = {
        "full1091": list(original), "pilot80": list(pilot),
        "omitted_questions1011": [s for s in original if s not in pilot],
        "pilot_documents_all_questions": [s for s,c in original.items() if c["input"]["doc_id"] in docs],
        "pilot_documents_omitted_questions": [s for s,c in original.items() if c["input"]["doc_id"] in docs and s not in pilot],
        "unselected_documents_all_questions": [s for s,c in original.items() if c["input"]["doc_id"] not in docs],
        "full_short_documents_le30": [s for s,c in original.items() if page_counts[c["input"]["doc_id"]] <= 30],
        "full_long_documents_gt30": [s for s,c in original.items() if page_counts[c["input"]["doc_id"]] > 30],
        "pilot_short_documents_le30": [s for s,c in pilot.items() if page_counts[c["input"]["doc_id"]] <= 30],
        "pilot_long_documents_gt30": [s for s,c in pilot.items() if page_counts[c["input"]["doc_id"]] > 30],
        "pilot_same_candidates": [s for s in pilot if cp[s]["same_candidate_set"]],
        "pilot_different_candidates": [s for s in pilot if not cp[s]["same_candidate_set"]],
    }
    historical = {}
    for name, ids in group_ids.items():
        historical[name] = dict(pairing(ids, scores["sdp"], scores["sd"]),
                                documents=len({original[s]["input"]["doc_id"] for s in ids}))
    reviews = rows("research/results/T025/reviewed224.jsonl")
    stage_counts = {}
    for name, pred in (("pilot18",lambda r:r["sample_id"] in pilot), ("omitted206",lambda r:r["sample_id"] not in pilot)):
        chosen = [r for r in reviews if pred(r)]
        stages = {}
        for st in sorted({r["primary_stage"] for r in reviews}):
            w = sum(r["primary_stage"] == st and r["direction"] == "sdp_win" for r in chosen)
            l = sum(r["primary_stage"] == st and r["direction"] == "sdp_loss" for r in chosen)
            stages[st] = dict(wins=w, losses=l, net=w-l)
        stage_counts[name] = dict(n=len(chosen), stages=stages)
    arms = {(t,a): load_arm(t,a,pilot) for t,aas in (("T023",("local","official")),("T024",("cached","online"))) for a in aas}
    comparison23 = compare_arms(arms["T023","local"], arms["T023","official"], pilot)
    comparison24 = compare_arms(arms["T024","cached"], arms["T024","online"], pilot)
    repeat_local = compare_arms(arms["T023","local"], arms["T024","cached"], pilot)
    check(comparison23["all"]["equality_counts"]["same_navigation_request_outside_summaries"] == 80, "T023 only navigation summaries actively differ")
    check(comparison24["same_candidates"]["n"] == 55 and comparison24["same_candidates"]["equality_counts"]["same_navigation_request"] == 55, "T024 55 no exposure change")
    check(repeat_local["all"]["equality_counts"]["same_navigation_request"] == 80, "same local plus cache navigation across pilots")
    old_checks = {}
    for method in ("sd", "sdp"):
        events = rows(f"research/results/T021/formal/{method}/requests.jsonl")
        starts = defaultdict(list)
        for event in events:
            if event["event"] == "start" and event["sample_id"] in pilot:
                starts[event["sample_id"]].append(event)
        details = []
        for sid, row in pilot.items():
            ordered = sorted(starts[sid], key=lambda r:r["started_unix"])
            check(len(ordered) == 3, "old pilot exactly three physical calls")
            payloads = [wire(e,"request") for e in ordered]
            trace_data = bind(baseline_results[method][sid]["trace_path"])
            check(sha(trace_data) == baseline_results[method][sid]["trace_sha256"], "old pilot trace hash")
            trace = json.loads(trace_data)
            stages = Counter(e["event"] for e in trace["trace"])
            check(stages["qa_input"] == 1 and stages["retrieval_raw"] == 2, "old prefix one QA only plus unused retrieval")
            check(all("seed" not in request for request in payloads), "old actual wire no seed")
            current = arms["T023","local"][sid]["requests"]["retrieval"]
            without_seed = copy.deepcopy(current); without_seed.pop("seed",None)
            candidate_event = next(e for e in trace["trace"] if e["event"] == "candidates")
            candidate_expected = cp[sid]["candidate_pages"] if method == "sd" else row["candidate_pages"]
            check(candidate_event["candidates"] == candidate_expected, "old first candidate ranks reproduced by pilot sources")
            details.append(dict(sample_id=sid, physical_calls=len(payloads), qa_events=stages["qa_input"],
                                qa_image_count=ordered[1]["image_count"],
                                request_endpoints=sorted({e["url"] for e in ordered}),
                                old_navigation_request_sha256=canonical(payloads[0]),
                                same_navigation_as_local_pilot_except_seed=canonical(payloads[0]) == canonical(without_seed)))
        old_checks[method] = dict(cases=80, calls=240, actual_seed_present=0, actual_qa_events=80,
                                  qa_above9_ids=[r["sample_id"] for r in details if r["qa_image_count"] > 9],
                                  qa_max_images=max(r["qa_image_count"] for r in details),
                                  request_endpoints=sorted({u for r in details for u in r["request_endpoints"]}),
                                  same_navigation_as_local_pilot_except_seed=sum(r["same_navigation_as_local_pilot_except_seed"] for r in details), details=details)
    metrics = {t:read(f"research/results/{t}/metrics.json") for t in ("T023","T024")}
    primary = {}
    for t, first, second in (("T023","local","official"),("T024","cached","online")):
        primary[t] = pairing(pilot, {s:arms[t,first][s]["score"] for s in pilot}, {s:arms[t,second][s]["score"] for s in pilot})
        registered = metrics[t]["primary_local_minus_official" if t == "T023" else "primary_cached_minus_online"]["all"]
        check(primary[t]["wins"] == registered["wins"] and primary[t]["losses"] == registered["losses"] and primary[t]["exact_mcnemar_p"] == registered["exact_mcnemar_p"], "old primary result independently reproduced")
        primary[t]["registered_document_cluster_bootstrap95"] = registered["document_cluster_bootstrap95"]
    repeat_pairing = pairing(pilot, {s:arms["T024","cached"][s]["score"] for s in pilot}, {s:arms["T023","local"][s]["score"] for s in pilot})
    conclusions = [
        {"type":"scope_mismatch_if_used_as_explanation", "finding":"The 80 old sampled questions have 9 local wins and 9 losses (48 vs 48), while all 36 net old gains lie in the 1011 omitted questions. Random metadata sampling itself is valid; this realized sample cannot be treated as direct decomposition of a 36-question gain it does not contain."},
        {"type":"target_population_limit", "finding":"One unique document per question plus fixed single/multi/NA quotas is not the question-weighted full1091 estimand. Selected80 documents contain684 old questions/net+12; the55 omitted documents contain407 old questions/net+24. This is descriptive sampling heterogeneity, not outcome-based sample selection."},
        {"type":"partial_treatment_limit", "finding":"T024 changed actual candidate-set exposure in25/80 cases only. Forty-eight documents have at most30 pages, and7 more long documents have the same top30 set. Keeping these55 is correct for its all80 resource-source estimand, but dilutes precision for the changed-set conditional estimand; rank-only differences are removed by numeric page sorting."},
        {"type":"identification_gap", "finding":"The common pilot 2x2 is incomplete: local-summary/cache has2 fresh executions, official-summary/cache1, local-summary/online1, official-summary/online0. Summary-by-candidate interaction is not identifiable. The historical SD arm cannot fill the missing cell because it has different cap/retry/seed/execution conditions."},
        {"type":"execution_variation_observed", "finding":"Identical full navigation requests including seed yield differing generated selections/QA/terminal scores in T024; T023-local versus T024-cached also repeats identical80 navigation payloads. Therefore one fresh pair is noisy even with explicit seeds. This does not prove that the old full+36 is all randomness, and no variance correction or causal contribution is inferred."},
        {"type":"budget_control_verified", "finding":"The two arms within each pilot share the same seed, max16384, thinking-off and two-stage effective prefix; summaries are the only active T023 navigation difference, candidate payload the only active T024 navigation difference. The explicit seed is common within-pilot but absent in old T021 wire, so old-to-fresh outcomes are not a matched rerun attribution."},
        {"type":"max_iter_not_a_new_QA_round", "finding":"All160 old SD/SDP pilot trajectories contain exactly3 physical calls and1 QA; the third call is retrieval only. Pilots use the effective first2-call prefix. Changing max_iter3 to2 removes unused work rather than providing an extra answer opportunity; no effect on prior calls is proven for every scheduling condition."},
        {"type":"incorrect_interpretation_to_retract", "finding":"Neither CI spanning zero nor p=1 establishes equivalence or component uselessness. Existing T023CI[-7.5,+10] and T024CI[-7.5,+7.5] percentage points both contain full-system3.30pp, although conditional and full-system estimands differ. Adding their point estimates or subtracting them from36 has no identification basis."},
        {"type":"not_short_summary_ablation", "finding":"T023 swaps complete existing summary resources, preserving length, tags, empty strings and content together. It is not an isolated summary-length/short-summary ablation, so it cannot establish a short-summary mechanism's presence or absence."},
    ]
    services = server_scope()
    output = dict(version="T026_control_design_audit_v1", passed=True,
                  reproduction_command="python3 -m src.t026.control_design", checks=dict(CHECKS),
                  assertions=sum(CHECKS.values()), new_generation_calls=0,new_judge_calls=0,
                  new_encoder_calls=0,gpu_used=False,fixed_baseline_rerun=False,
                  historical_pairings=historical, historical_discordance_stage_coverage=stage_counts,
                  primary_pilot_pairings=primary, repeated_local_cache_pairing_T024_minus_T023=repeat_pairing,
                  pilot_summary_swap_wire=comparison23, pilot_candidate_swap_wire=comparison24,
                  repeated_local_cache_wire=repeat_local, old80_wire_scope=old_checks,
                  server_and_client_scope=services,
                  factorial_coverage={"local_summary_cached_candidates":["T023/local","T024/cached"],
                                      "official_summary_cached_candidates":["T023/official"],
                                      "local_summary_online_candidates":["T024/online"],
                                      "official_summary_online_candidates":[],
                                      "interaction_identifiable":False,
                                      "historical_SD_not_common_condition_cell":True},
                  registered_configs={"T023":plan23["config"],"T024":plan24["config"]},
                  actual_candidate_exposure=dict(changed_set=25,unchanged_set=55,short_all_pages=48,long_same_set=7),
                  conclusions=conclusions, inputs=INPUTS)
    # Verify that this read-only analysis did not mutate any bound source input.
    for path, expected in list(INPUTS.items()):
        check(sha(Path(path).read_bytes()) == expected, "all bound inputs unchanged at exit")
    output["checks"] = dict(CHECKS); output["assertions"] = sum(CHECKS.values())
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(json.dumps(output, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({"passed":True,"assertions":output["assertions"],"output":str(OUT),
                      "old_full":historical["full1091"],"old_pilot":historical["pilot80"],
                      "fresh_local_repeat":repeat_pairing,
                      "repeat_wire":repeat_local["all"],"new_model_calls":0},ensure_ascii=False))


if __name__ == "__main__":
    main()
