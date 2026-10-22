"""Read-only post-freeze review of T024 candidate exposure and output variation.

Run with the mpdoc Python. This analysis does not construct a model client and
does not form part of the frozen generation or grading executable sources.
"""
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "research/results/T024"
ARMS = ("cached", "online")


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def raw(trace, stage):
    return [event["raw_content"] for event in trace["trace"] if event["event"] == stage + "_raw"]


def main():
    plan = json.loads((OUT / "plan.json").read_text())
    metrics = json.loads((OUT / "metrics.json").read_text())
    cases = plan["cases"]
    results = {arm: {row["sample_id"]: row for row in rows(OUT / "arms" / arm / "results.jsonl")}
               for arm in ARMS}
    scores = {(row["sample_id"], row["arm"]): row for row in rows(OUT / "judgments.jsonl")}
    ledgers = {arm: rows(OUT / "arms" / arm / "requests.jsonl") for arm in ARMS}
    requests = {arm: {event["sample_id"]: {} for event in ledgers[arm] if event["event"] == "start"}
                for arm in ARMS}
    inputs = [OUT / "plan.json", OUT / "freeze.json", OUT / "metrics.json",
              OUT / "judgments.jsonl", Path(__file__)]
    for arm in ARMS:
        inputs += [OUT / "arms" / arm / name for name in ("results.jsonl", "requests.jsonl")]
        for event in ledgers[arm]:
            if event["event"] != "start":
                continue
            wire_path = Path(event["request_path"])
            body = gzip.decompress(wire_path.read_bytes())
            assert hashlib.sha256(body).hexdigest() == event["request_sha256"]
            assert sha(wire_path) == event["request_stored_sha256"]
            requests[arm][event["sample_id"]].setdefault(event["stage"], []).append(digest(json.loads(body)))
    details = []
    for case in cases:
        sid = case["sample_id"]
        cached, online = [results[arm][sid] for arm in ARMS]
        traces = [json.loads(Path(row["trace_path"]).read_text()) for row in (cached, online)]
        for row in (cached, online):
            assert sha(row["trace_path"]) == row["trace_sha256"]
        same_set = set(cached["candidate_pages"]) == set(online["candidate_pages"])
        same_navigation_payload = requests["cached"][sid]["retrieval"] == requests["online"][sid]["retrieval"]
        if same_set:
            assert same_navigation_payload
        first_score, second_score = [scores[sid, arm]["score"] for arm in ARMS]
        details.append(dict(
            sample_id=sid, document=case["input"]["doc_id"], group=case["group"],
            same_candidate_set=same_set, same_complete_navigation_wire=same_navigation_payload,
            same_navigation_raw_text=raw(traces[0], "retrieval") == raw(traces[1], "retrieval"),
            same_generated_document_summary=traces[0].get("document_summary") == traces[1].get("document_summary"),
            same_qa_page_order=cached["pages_for_qa"] == online["pages_for_qa"],
            same_qa_page_set=set(cached["pages_for_qa"]) == set(online["pages_for_qa"]),
            same_complete_qa_wire=requests["cached"][sid]["qa"] == requests["online"][sid]["qa"],
            same_qa_raw_text=raw(traces[0], "qa") == raw(traces[1], "qa"),
            same_final_answer_text=cached["predicted_answer"] == online["predicted_answer"],
            cached_score=first_score, online_score=second_score,
            score_discordant=first_score != second_score,
            cached_execution_status=cached["execution_status"], online_execution_status=online["execution_status"],
            cached_extraction_status=cached["final_extraction"]["status"],
            online_extraction_status=online["final_extraction"]["status"],
            cached_selected_pages=cached["pages_for_qa"], online_selected_pages=online["pages_for_qa"],
            navigation_wire_sha256={arm: requests[arm][sid]["retrieval"] for arm in ARMS},
            qa_wire_sha256={arm: requests[arm][sid]["qa"] for arm in ARMS},
            cached_trace_sha256=cached["trace_sha256"], online_trace_sha256=online["trace_sha256"]))
    groups = {}
    for name, selected in (("all", details),
                           ("same_candidate_set", [row for row in details if row["same_candidate_set"]]),
                           ("different_candidate_set", [row for row in details if not row["same_candidate_set"]])):
        fields = ("same_complete_navigation_wire", "same_navigation_raw_text", "same_generated_document_summary",
                  "same_qa_page_order", "same_qa_page_set", "same_complete_qa_wire", "same_qa_raw_text", "same_final_answer_text")
        groups[name] = dict(
            pairs=len(selected), equality_counts={field: sum(row[field] for row in selected) for field in fields},
            cached_correct=sum(row["cached_score"] for row in selected),
            online_correct=sum(row["online_score"] for row in selected),
            score_discordant_ids=[row["sample_id"] for row in selected if row["score_discordant"]],
            same_navigation_wire_but_discordant_score_ids=[row["sample_id"] for row in selected
                                                         if row["same_complete_navigation_wire"] and row["score_discordant"]],
            same_qa_wire_but_discordant_score_ids=[row["sample_id"] for row in selected
                                                if row["same_complete_qa_wire"] and row["score_discordant"]],
            cached_execution_failure_ids=[row["sample_id"] for row in selected if row["cached_execution_status"] == "failed"],
            online_execution_failure_ids=[row["sample_id"] for row in selected if row["online_execution_status"] == "failed"])
        primary = metrics["primary_cached_minus_online"][name]
        assert primary["expected_n"] == len(selected)
        assert len(groups[name]["score_discordant_ids"]) == primary["wins"] + primary["losses"]
    assert groups["same_candidate_set"]["pairs"] == groups["same_candidate_set"]["equality_counts"]["same_complete_navigation_wire"] == 55
    assert groups["different_candidate_set"]["pairs"] == 25
    output = dict(
        passed=True, model_or_api_calls=0, plan_sha256=sha(OUT / "plan.json"), groups=groups,
        primary_statistical_result=metrics["primary_cached_minus_online"]["all"],
        interpretations=[
            "Both arms scored 49/80; the paired observed difference is zero, with exact McNemar p=1 and document-bootstrap 95% interval [-7.5,+7.5] percentage points.",
            "The 55 equal-candidate-set pairs transmitted identical complete navigation payloads, yet generated selections/answers and five terminal scores varied. These five score discrepancies cannot be caused by a candidate-content difference in those pairs.",
            "Among equal complete QA payloads, mmlb-0586 and mmlb-0429 differ in terminal-score outcome because one arm lacks a valid final answer and receives the registered execution-zero overlay. This is generation/terminal-format variation, not observed disagreement between two valid GPT judge calls.",
            "On the 25 changed-candidate-set pairs, cached candidates scored 16/25 versus 15/25 (2 wins, 1 loss). This is a descriptive subset with a wide interval [-8,+20] percentage points and does not establish a stable candidate-source advantage.",
            "Identical seeds and payloads did not produce identical outputs in every pair; this review identifies the observed variation but does not isolate its backend cause.",
            "The pilot provides no affirmative attribution of the historical full-benchmark local advantage to candidate source; it also does not establish equivalence or prove a zero population effect.",
            "The contrast concerns the two existing candidate resources, including their generation environments/precision/device history; it does not isolate cache storage or any one encoder implementation difference.",
            "The fixed historical baseline outputs and scores were not regenerated or updated. No new method or outcome-driven expansion was tested."],
        details=details, inputs={str(path): sha(path) for path in inputs},
        reproduction_command="/home/yzx/doct/artifacts/envs/mpdoc/bin/python research/results/T024/statistical_interpretation_review.py")
    (OUT / "statistical_interpretation_review.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"passed": True, "groups": groups, "model_or_api_calls": 0}, ensure_ascii=False))


if __name__ == "__main__":
    main()
