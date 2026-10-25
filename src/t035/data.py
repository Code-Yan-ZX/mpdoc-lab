"""CPU-only, fixed-cohort preparation for the T035 reading-ceiling pilot.

Historical scores and annotated page coverage define the diagnostic cohort;
neither historical predictions nor reference answer strings rank the cases.
The explicit ``model_input`` projection never contains either of those fields.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T035"
ART = Path("/home/yzx/doct/artifacts/T035")
SEED = 20261025
IDENTITIES = Path("/home/yzx/doct/artifacts/T033/inventory_v1/identity_selected_pages.jsonl")
PRIOR_INDEX = Path("/home/yzx/doct/artifacts/T033/inventory_v1/prior_and_anomaly_source_indices.json")
BASELINE_ROOT = ROOT / "research/results/T029_r2/arms/r1/s1c0p0"
BASELINE = BASELINE_ROOT / "results.jsonl"
REQUESTS = BASELINE_ROOT / "requests.jsonl"
COHORT = ROOT / "research/results/T029/cohort.jsonl"
SCORES = ROOT / "research/results/T029_r2/judging_final/per_case_contributions.csv"
REGIONS = ROOT / "research/results/T032/inventory_regions.json"
CONTRACT = ROOT / "research/baselines/sd_docmemo_summary_v1.json"
T031 = ROOT / "research/results/T031/plan.json"
T032 = ROOT / "research/results/T032/selection.json"
T034 = ROOT / "research/results/T034/selection.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def save_new(path, value):
    path = Path(path)
    content = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    if path.exists() and path.read_bytes() != content:
        raise ValueError(f"Refusing to replace frozen data: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(content)


def population(cases):
    return dict(cases=len(cases), physical_pdfs=len({c["pdf_sha256"] for c in cases}),
                historical_scores=dict(Counter(str(c["historical_score"]) for c in cases)),
                groups=dict(Counter(c["group"] for c in cases)),
                strata=dict(Counter(f"{c['historical_score']}:{c['group']}" for c in cases)))


def inventory():
    contract = json.loads(CONTRACT.read_text())
    contract_assets = {item["path"]: item["sha256"] for item in contract["assets"]}
    for path in (BASELINE, SCORES, COHORT, REQUESTS):
        expected = contract_assets.get(str(path.relative_to(ROOT)))
        if expected is not None and sha(path) != expected:
            raise ValueError(f"Frozen baseline changed: {path}")
    if sha(IDENTITIES) != "5edeb000e6417049d464ee19f85fd9a76264786fdb0dea57443f1e1ffeb9f30d":
        raise ValueError("T033 identity projection changed")
    if sha(PRIOR_INDEX) != "9a8ad0c93c6d4099e1155ab1825c001a23c109fbae39cacb1cb7789ae0c9305b":
        raise ValueError("T033 anomaly/prior index changed")
    identities = list(rows(IDENTITIES))
    by_id = {r["sample_id"]: r for r in identities}
    # Deliberately discard the old prediction and every reference answer before
    # eligibility or ranking. Evidence page IDs are allowed for ceiling sampling.
    baseline = {r["sample_id"]: dict(
        execution_status=r.get("execution_status"),
        terminal_status=r.get("final_extraction", {}).get("status"),
        has_terminal_answer=bool(r.get("predicted_answer")),
        final_truncated=r.get("final_truncated", False),
        final_finish_reason=r.get("final_finish_reason"),
        source_trace_path=r["trace_path"], source_trace_sha256=r["trace_sha256"],
        seed=r["seed"], pages_for_qa=r["pages_for_qa"])
        for r in rows(BASELINE)}
    annotated_pages = {r["sample_id"]: r["analysis_input"].get("evidence_pages", []) for r in rows(COHORT)}
    with SCORES.open() as stream:
        scores = {r["sample_id"]: int(float(r["score:s1c0p0"])) for r in csv.DictReader(stream)}
    if len(by_id) != 1091 or set(by_id) != set(baseline) or set(by_id) != set(scores):
        raise ValueError("Expected all 1091 frozen baseline cases")
    layout = {r["sample_id"]: r for r in json.loads(REGIONS.read_text())["cases"]}
    t031_pdfs = {by_id[sid]["pdf_sha256"] for sid in json.loads(T031.read_text())["cases"]}
    t032_dev_pdfs = {by_id[r["sample_id"]]["pdf_sha256"] for r in json.loads(T032.read_text())["cases"]
                     if r["split"] == "dev"}
    t034_pdfs = {r["pdf_sha256"] for r in json.loads(T034.read_text())["cases"]}
    excluded = Counter()
    eligible = []
    for item in identities:
        sid = item["sample_id"]
        old = baseline[sid]
        evidence = annotated_pages[sid]
        reason = None
        if item["known_pdf_identity_anomaly"] or item["known_anomaly_pdf_sha"]:
            reason = "known_identity_anomaly_entire_pdf"
        elif item["pdf_sha256"] in t034_pdfs:
            reason = "T034_any_selected_pdf"
        elif item["prior_T030_pdf"] or item["pdf_sha256"] in t031_pdfs:
            reason = "T030_or_T031_development_pdf"
        elif item["pdf_sha256"] in t032_dev_pdfs:
            reason = "T032_development_pdf"
        elif item["group"] not in ("single", "multi"):
            reason = "not_annotated_answerable_single_or_multi"
        elif (old["execution_status"] != "success" or old["terminal_status"] != "success"
              or not old["has_terminal_answer"] or old["final_truncated"]
              or old["final_finish_reason"] != "stop"):
            reason = "not_normal_complete_terminal_answer"
        elif not evidence:
            reason = "no_annotated_evidence_pages"
        elif not set(evidence).issubset(item["selected_pages"]):
            reason = "annotated_evidence_not_fully_in_actual_qa"
        elif not item["selected_pages"] or len(item["selected_pages"]) > 8:
            reason = "actual_qa_page_count_outside_1_to_8"
        elif sid not in layout or not layout[sid].get("trigger", False):
            reason = "no_nontrivial_cached_table_or_figure_group"
        if reason:
            excluded[reason] += 1
            continue
        if old["pages_for_qa"] != item["selected_pages"]:
            raise ValueError(f"QA order disagrees with identity projection: {sid}")
        cache_path = Path(item["region_cache_path"])
        cache = json.loads(cache_path.read_text())
        if (cache["pdf_sha256"] != item["pdf_sha256"]
                or {p["page"] for p in cache["pages"]} != set(item["selected_pages"])
                or any(p.get("rotation", 0) for p in cache["pages"])):
            raise ValueError(f"Cached layout identity/page/rotation mismatch: {sid}")
        eligible.append(dict(sample_id=sid, dataset_index=item["dataset_index"], group=item["group"],
                             input=dict(doc_id=item["doc_id"], question=item["question"]),
                             pdf_path=item["pdf_path"], pdf_sha256=item["pdf_sha256"],
                             pages_for_qa=item["selected_pages"],
                             region_cache_path=str(cache_path), region_cache_sha256=sha(cache_path),
                             region_stats=layout[sid]["region_stats"],
                             historical_score=scores[sid], evidence_pages=evidence,
                             prior_T032_confirmation_pdf=bool(item["prior_T032_pdf"]),
                             **{k: old[k] for k in ("seed", "source_trace_path", "source_trace_sha256")}))
    source_files = dict(identity_projection=IDENTITIES, prior_projection=PRIOR_INDEX, baseline=BASELINE,
                        baseline_contract=CONTRACT, cohort=COHORT, scores=SCORES,
                        region_inventory=REGIONS, T031_plan=T031, T032_selection=T032,
                        T034_selection=T034, selection_code=Path(__file__).resolve())
    return dict(experiment="T035", schema_version=1, seed=SEED,
                baseline=dict(id="sd_docmemo_summary_v1", experiment="T029", arm="s1c0p0", replica=1,
                              frozen_correct=661, total=1091),
                rules=dict(normal_terminal=True, annotated_answerable_groups=["single", "multi"],
                           all_annotated_evidence_already_in_actual_qa=True, max_actual_qa_pages=8,
                           any_actual_qa_page_has_nontrivial_table_or_figure_group=True,
                           score_stratification_only=True, answers_or_predictions_used_for_ranking=False,
                           max_selected_cases_per_physical_pdf=1,
                           excluded_entire_pdf_sources=["T034_all_56_cases", "T030_development", "T031_development",
                                                        "T032_development_8", "known_identity_anomalies"]),
                source_files={k: dict(path=str(p), sha256=sha(p)) for k, p in source_files.items()},
                excluded_counts=dict(excluded), eligible=population(eligible),
                excluded_pdf_sha256=dict(T031=sorted(t031_pdfs), T032_dev=sorted(t032_dev_pdfs),
                                         T034_all=sorted(t034_pdfs)), cases=eligible)


def choose(cases, seed=SEED):
    """Round-robin four strata, each eight, with strictly distinct PDFs."""
    quotas = {(0, "single"): 8, (0, "multi"): 8, (1, "single"): 8, (1, "multi"): 8}
    selected, used = [], set()
    while any(quotas.values()):
        progress = False
        for key in quotas:
            if not quotas[key]:
                continue
            available = [c for c in cases if (c["historical_score"], c["group"]) == key
                         and c["pdf_sha256"] not in used]
            if not available:
                continue
            case = min(available, key=lambda c: digest(dict(seed=seed, sample_id=c["sample_id"])))
            selected.append(case)
            used.add(case["pdf_sha256"])
            quotas[key] -= 1
            progress = True
        if not progress:
            raise ValueError(f"Cannot fill fixed quotas without changing rules: {quotas}")
    return selected


def prepare_inventory(output=OUT):
    report = inventory()
    proposal = choose(report["cases"])
    report["proposed_selection"] = population(proposal)
    report["proposed_sample_ids_in_order"] = [c["sample_id"] for c in proposal]
    save_new(Path(output) / "inventory.json", report)
    return dict(eligible=report["eligible"], proposed=report["proposed_selection"],
                sample_ids=report["proposed_sample_ids_in_order"])


def freeze_selection(output=OUT):
    output = Path(output)
    report = json.loads((output / "inventory.json").read_text())
    if report["source_files"]["selection_code"]["sha256"] != sha(__file__):
        raise ValueError("Data code changed since inventory")
    selected = choose(report["cases"])
    if [c["sample_id"] for c in selected] != report["proposed_sample_ids_in_order"]:
        raise ValueError("Selection differs from fixed inventory proposal")
    # Evaluation references are first projected into selected cases only after
    # identities/order are fixed. They never enter the model_input projection.
    private = {r["sample_id"]: r["analysis_input"] for r in rows(COHORT)}
    cases = []
    for item in selected:
        model_input = {k: v for k, v in item.items() if k not in
                       ("historical_score", "evidence_pages", "prior_T032_confirmation_pdf", "region_stats")}
        evaluation_only = dict(historical_score=item["historical_score"],
                               historical_score_source="T029:s1c0p0:r1", analysis_input=private[item["sample_id"]],
                               prior_T032_confirmation_pdf=item["prior_T032_confirmation_pdf"])
        cases.append(dict(sample_id=item["sample_id"], model_input=model_input, evaluation_only=evaluation_only))
    selection = dict(experiment="T035", schema_version=1, status="frozen_before_source_annotation_and_generation",
                     selection_seed=SEED, inventory_sha256=sha(output / "inventory.json"),
                     selection_policy="Four strata in fixed order: wrong-single, wrong-multi, correct-single, correct-multi; 8 each; lowest seeded SHA256 first; one case per physical PDF.",
                     counts=population(selected), cases=cases,
                     limitations=["Internal ceiling pilot selected by historical correctness and annotated evidence-page coverage.",
                                  "All cases were exposed in historical full-cohort experiments; no fresh-generalization claim.",
                                  "T032 confirmation PDFs may remain; every T032 development PDF is excluded.",
                                  "No replacement after source annotation, model generation or judgments."])
    save_new(output / "selection.json", selection)
    return dict(cases=len(cases), pdfs=len({c["model_input"]["pdf_sha256"] for c in cases}),
                selection_sha256=sha(output / "selection.json"))


def materialize_originals(output=OUT, art=ART):
    """Recover exact QA PNG bytes/order and unchanged navigation text on CPU."""
    from PIL import Image
    output, art = Path(output), Path(art)
    selection = json.loads((output / "selection.json").read_text())
    wanted = {c["sample_id"] for c in selection["cases"]}
    requests = {r["sample_id"]: r for r in rows(REQUESTS)
                if r["event"] == "end" and r["stage"] == "qa" and r["sample_id"] in wanted}
    cases = []
    for selected in selection["cases"]:
        item = selected["model_input"]
        sid = item["sample_id"]
        event = requests[sid]
        wire = event["request_wire"]
        if sha(wire["path"]) != wire["stored_sha256"]:
            raise ValueError(f"Stored original request changed: {sid}")
        raw = gzip.decompress(Path(wire["path"]).read_bytes())
        if hashlib.sha256(raw).hexdigest() != wire["sha256"]:
            raise ValueError(f"Original wire bytes changed: {sid}")
        original = json.loads(raw)
        canonical_request = json.dumps(original, sort_keys=True, ensure_ascii=False,
                                       separators=(",", ":")).encode()
        if hashlib.sha256(canonical_request).hexdigest() != event["request_sha256"]:
            raise ValueError(f"Original payload canonical hash changed: {sid}")
        if sha(item["source_trace_path"]) != item["source_trace_sha256"]:
            raise ValueError(f"Original source trace changed: {sid}")
        trace = json.loads(Path(item["source_trace_path"]).read_text())
        parts = [p for p in original["messages"][0]["content"] if p["type"] == "image_url"]
        if len(parts) != len(item["pages_for_qa"]):
            raise ValueError(f"Original page-image count mismatch: {sid}")
        images = []
        for index, (page, part) in enumerate(zip(item["pages_for_qa"], parts)):
            url = part["image_url"]["url"]
            if not url.startswith("data:image/png;base64,"):
                raise ValueError("Only original embedded PNG inputs are permitted")
            data = base64.b64decode(url.split(",", 1)[1], validate=True)
            path = art / "prepared" / sid / f"{index:02d}_page{page}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.read_bytes() != data:
                raise ValueError(f"Existing prepared pixels changed: {path}")
            if not path.exists():
                path.write_bytes(data)
            with Image.open(path) as image:
                width, height = image.size
            images.append(dict(path=str(path), page=page, sha256=sha(path), width=width, height=height,
                               original_qa_image_index=index))
        cache = json.loads(Path(item["region_cache_path"]).read_text())
        prepared_input = dict(**item, originals=images, images=images,
                              document_summary=trace.get("document_summary", ""),
                              source_request_sha256=event["request_sha256"], source_request_wire=wire,
                              layout_candidates=dict(pages=cache["pages"], groups=cache["groups"], regions=cache["regions"]))
        cases.append(dict(sample_id=sid, model_input=prepared_input, evaluation_only=selected["evaluation_only"]))
    prepared = dict(experiment="T035", schema_version=1, selection_sha256=sha(output / "selection.json"),
                    cases=cases, original_images=sum(len(c["model_input"]["originals"]) for c in cases))
    save_new(output / "prepared.json", prepared)
    return dict(cases=len(cases), original_images=prepared["original_images"], prepared_sha256=sha(output / "prepared.json"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("inventory", "freeze-selection", "materialize"))
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    funcs = {"inventory": prepare_inventory, "freeze-selection": freeze_selection, "materialize": materialize_originals}
    print(json.dumps(funcs[args.action](args.output), ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
