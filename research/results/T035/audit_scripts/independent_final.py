"""Independent CPU audit. Refuses to read new scores before full analysis exists.

No generation, evaluator, runner or analysis functions are imported. This file
does not send requests and never assigns a benchmark judgment.
"""
from __future__ import annotations

import argparse
import ast
import base64
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np


ROOT = Path("/home/yzx/doct/mpdoc-lab")
OUT = ROOT / "research/results/T035"
ARMS = ("A", "B", "C", "D")
SEED = 20261025
BOOTSTRAPS = 10000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def wire(spec):
    assert sha(spec["path"]) == spec["stored_sha256"], "Compressed HTTP wire hash changed"
    raw = gzip.decompress(Path(spec["path"]).read_bytes())
    assert hashlib.sha256(raw).hexdigest() == spec["sha256"], "HTTP body hash changed"
    return json.loads(raw)


def usage(values):
    known = {key: 0 for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    unknown = 0
    values = list(values)
    for entry in values:
        complete = isinstance(entry, dict) and all(type(entry.get(k)) in (int, float)
                    and math.isfinite(entry[k]) and entry[k] >= 0 for k in known)
        unknown += not complete
        for key in known:
            value = entry.get(key) if isinstance(entry, dict) else None
            if type(value) in (int, float) and math.isfinite(value) and value >= 0:
                known[key] += value
    return dict(requests=len(values), usage_complete=not unknown, unknown_usage_requests=unknown,
                token_sums=None if unknown else known, known_token_sums_lower_bound=known)


def compare_float(left, right):
    return math.isclose(float(left), float(right), rel_tol=0, abs_tol=1e-12)


def hist(case):
    return int(case.get("historical_score", case.get("evaluation_only", {}).get("historical_score")))


def numerical_diagnosis(cases, score, arm):
    old_wrong = [c for c in cases if hist(c) == 0]
    old_right = [c for c in cases if hist(c) == 1]
    rescues = [c for c in old_wrong if score[c["sample_id"], "A"] == 0
               and score[c["sample_id"], arm] == 1]
    harms = [c["sample_id"] for c in old_right if score[c["sample_id"], arm] == 0]
    paired_harms = [c["sample_id"] for c in old_right if score[c["sample_id"], "A"] == 1
                    and score[c["sample_id"], arm] == 0]
    return dict(rescue_ids=[c["sample_id"] for c in rescues], rescue_pdf_clusters=len({c["pdf_sha256"] for c in rescues}),
                historical_correct_loss_ids=harms, historical_correct_paired_A_loss_ids=paired_harms,
                historical_wrong_n=len(old_wrong), historical_correct_n=len(old_right))


def contrast(cases, score, arm):
    groups = defaultdict(list)
    for case in cases:
        groups[case["pdf_sha256"]].append(score[case["sample_id"], arm] - score[case["sample_id"], "A"])
    wins = [c["sample_id"] for c in cases if score[c["sample_id"], arm] > score[c["sample_id"], "A"]]
    losses = [c["sample_id"] for c in cases if score[c["sample_id"], arm] < score[c["sample_id"], "A"]]
    counts = np.array([len(v) for v in groups.values()], dtype=float)
    sums = np.array([sum(v) for v in groups.values()], dtype=float)
    sample = np.random.default_rng(SEED).integers(0, len(groups), size=(BOOTSTRAPS, len(groups)))
    deltas = sums[sample].sum(axis=1) / counts[sample].sum(axis=1)
    n = len(wins) + len(losses)
    p = min(1., 2 * sum(math.comb(n, k) for k in range(min(len(wins), len(losses)) + 1)) / 2**n) if n else 1.
    return dict(win_ids=wins, loss_ids=losses, net_correct=len(wins)-len(losses),
                n=len(cases), physical_pdf_clusters=len(groups),
                physical_pdf_cluster_ci95=np.quantile(deltas, [.025, .975]).tolist(),
                question_level_exact_mcnemar_reference_p=p)


def analyze(output=OUT):
    output = Path(output)
    analysis_path = output / "analysis.json"
    # Do not move this guard below any predictions, scores, or model journals.
    if not analysis_path.exists():
        raise RuntimeError("Final analysis.json is not available. No new predictions or scores were opened.")
    analysis = read(analysis_path)
    assert analysis.get("complete_valid_scores") == 128 and analysis.get("complete_logical_generations") == 128
    plan = read(output / "plan.json")
    ph = sha(output / "plan.json")
    assert analysis["plan_sha256"] == ph
    assert plan["experiment"] == "T035" and tuple(plan["arms"]) == ARMS
    cases = plan["cases"]
    assert len(cases) == 32 and len({c["sample_id"] for c in cases}) == 32
    assert len({c["pdf_sha256"] for c in cases}) == 32
    assert Counter(hist(c) for c in cases) == {0: 16, 1: 16}
    expected = {(c["sample_id"], a) for c in cases for a in ARMS}
    by_id = {c["sample_id"]: c for c in cases}
    result, judgments = {}, {}
    for arm in ARMS:
        for r in rows(output / "arms" / arm / "results.jsonl"):
            key = r["sample_id"], arm
            assert key in expected and key not in result and r["arm"] == arm and r["plan_sha256"] == ph
            assert sha(r["trace_path"]) == r["trace_sha256"]
            result[key] = r
    for r in rows(output / "judgments.jsonl"):
        key = r["sample_id"], r["arm"]
        assert key in expected and key not in judgments and r["plan_sha256"] == ph
        assert r["unresolved_judge"] is False and type(r["score"]) in (int, float) and r["score"] in (0, 1)
        assert r["predicted_answer"] == result[key]["predicted_answer"]
        assert r["generation_fingerprint"] == digest(dict(result=result[key], analysis_input=by_id[key[0]]["analysis_input"]))
        assert r["judge_model"] == "gpt-6-luna" and r["judge_max_tokens"] == 512 and r["judge_temperature"] == 0
        assert r["add_notanswerable"] is True and r["automatic_retry"] is False
        if r["execution_failure"]:
            assert result[key]["execution_status"] == "failed" and r["score"] == 0 and r["raw_result"] is None
        else:
            assert isinstance(r["raw_result"], dict) and r["raw_result"]["score"] == r["score"]
        judgments[key] = r
    assert set(result) == expected == set(judgments)
    score = {key: r["score"] for key, r in judgments.items()}
    aggregates = {}
    diagnoses = {}
    contrasts = {}
    numerical_gates = {}
    for arm in ARMS:
        aggregates[arm] = dict(correct=sum(score[c["sample_id"], arm] for c in cases),
                               historical_correct_retained=sum(score[c["sample_id"], arm] for c in cases if hist(c) == 1),
                               historical_wrong_correct=sum(score[c["sample_id"], arm] for c in cases if hist(c) == 0),
                               execution_failure_ids=[c["sample_id"] for c in cases if result[c["sample_id"], arm]["execution_status"] == "failed"])
        assert analysis["aggregate"]["arms"][arm]["correct"] == aggregates[arm]["correct"]
        assert analysis["aggregate"]["arms"][arm]["n"] == 32
        diagnoses[arm] = numerical_diagnosis(cases, score, arm)
        target = analysis["intervention_diagnosis"][arm]
        for key in ("rescue_ids", "rescue_pdf_clusters", "historical_correct_loss_ids", "historical_correct_paired_A_loss_ids"):
            assert target[key] == diagnoses[arm][key], (arm, key)
        if arm == "A":
            continue
        contrasts[arm + "-A"] = contrast(cases, score, arm)
        target = analysis["aggregate"]["contrasts"][arm + "-A"]
        for key in ("win_ids", "loss_ids", "net_correct", "n", "physical_pdf_clusters"):
            assert target[key] == contrasts[arm + "-A"][key], (arm, key)
        for left, right in zip(target["physical_pdf_cluster_ci95"], contrasts[arm + "-A"]["physical_pdf_cluster_ci95"]):
            assert compare_float(left, right)
        assert compare_float(target["question_level_exact_mcnemar_reference_p"], contrasts[arm + "-A"]["question_level_exact_mcnemar_reference_p"])
        if arm in ("B", "C"):
            d = diagnoses[arm]
            numerical_gates[arm] = (len(d["rescue_ids"]) >= 4 and d["rescue_pdf_clusters"] >= 3
                                   and len(d["historical_correct_loss_ids"]) <= 1
                                   and len(d["historical_correct_paired_A_loss_ids"]) <= 1
                                   and contrasts[arm + "-A"]["net_correct"] > 0)
    # Frozen source/resource verification is independent of runner.load_plan.
    frozen_count = 0
    for name in ("freeze.json", "grading_freeze.json"):
        freeze = read(output / name)
        assert freeze["plan_sha256"] == ph
        for category in ("sources", "resources"):
            for path, expected_hash in freeze.get(category, {}).items():
                path = Path(path)
                path = path if path.is_absolute() else ROOT / path
                expected_hash = expected_hash["sha256"] if isinstance(expected_hash, dict) else expected_hash
                assert sha(path) == expected_hash, str(path)
                frozen_count += 1
    protected = read(output / "protected_scientific_assets.json")
    for protected_path, expected_hash in protected.items():
        assert sha(protected_path) == expected_hash, protected_path
    assert len(protected) == 159
    # Independent original-pixel and budget checks on the fixed plan.
    prepared = read(output / "prepared.json")
    original = {c["sample_id"]: c["model_input"] for c in prepared["cases"]}
    cfg = plan["config"]
    assert cfg["final_max_tokens"] == 8192 and cfg["generation_hard_cap"] == 128 and cfg["study_generation_hard_cap"] == 144
    input_checks = 0
    for case in cases:
        sid = case["sample_id"]
        assert case["input"] == original[sid]["input"] and case["pages_for_qa"] == original[sid]["pages_for_qa"]
        a = case["arm_inputs"]["A"]
        c = case["arm_inputs"]["C"]
        ident = lambda im: (im["page"], im["sha256"], im["width"], im["height"], im["visual_tokens"], im.get("bbox_normalized"))
        assert [ident(im) for im in a["images"]] == [ident(im) for im in c["images"]]
        assert [(im["page"], im["sha256"]) for im in a["images"]] == [(im["page"], im["sha256"]) for im in original[sid]["images"]]
        n_pages = len(case["pages_for_qa"])
        assert [ident(im) for im in case["arm_inputs"]["B"]["images"][:n_pages]] == [ident(im) for im in case["arm_inputs"]["D"]["images"][:n_pages]]
        assert case["budget_tokens"] == sum(im["visual_tokens"] for im in a["images"])
        for arm in ARMS:
            material = case["arm_inputs"][arm]
            assert sum(im["visual_tokens"] for im in material["images"]) <= case["budget_tokens"]
            assert len(material["text"]) <= cfg["max_aux_text_chars"]
            for im in material["images"]:
                assert im["page"] in case["pages_for_qa"] and sha(im["path"]) == im["sha256"]
                input_checks += 1
    # Physical generation accounting and actual request-wire equality.
    source_ast = ast.parse((ROOT / "src/t035/runner.py").read_text())
    instruction = next(ast.literal_eval(n.value) for n in source_ast.body if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == "FINAL_INSTRUCTION" for t in n.targets))
    def request_checks(directory, formal):
        starts, ends = {}, {}
        values = []
        for r in rows(directory / "requests.jsonl"):
            target = starts if r["event"] == "start" else ends if r["event"] == "end" else None
            assert target is not None and r["job_id"] not in target
            target[r["job_id"]] = r
        assert starts.keys() == ends.keys()
        for job, end in ends.items():
            start = starts[job]
            assert end["request_sha256"] == start["request_sha256"]
            assert end["status_code"] == 200 and end["outcome"] == "response_received" and end["automatic_retries"] == 0
            req = wire(start["request_wire"])
            assert digest(req) == start["request_sha256"]
            response = wire(end["response_wire"])
            values.append(response.get("usage"))
            if formal:
                sid = start["sample_id"]
                arm = start.get("arm", job.split(":", 1)[0])
                case = by_id[sid]
                material = case["arm_inputs"][arm]
                assert req["model"] == "docmemo-model" and req["max_tokens"] == 8192 and req["temperature"] == .1 and req["top_p"] == .001
                assert req["seed"] == case["seed"] and req["chat_template_kwargs"] == {"enable_thinking": False}
                content = req["messages"][0]["content"]
                context = dict(question=case["input"]["question"], doc_id=case["input"]["doc_id"],
                               physical_pages=case["pages_for_qa"], navigation_overview=case["document_summary"])
                expected_text = instruction + "\nINPUT:\n" + canonical(context).decode() + "\nLOCAL_DOCUMENT_TEXT:\n" + material["text"]
                assert content[0] == dict(type="text", text=expected_text)
                images = [part for part in content if part["type"] == "image_url"]
                assert len(images) == len(material["images"])
                for part, im in zip(images, material["images"]):
                    assert hashlib.sha256(base64.b64decode(part["image_url"]["url"].split(",", 1)[1])).hexdigest() == im["sha256"]
        return dict(physical_requests=len(starts), usage=usage(values))
    generation = request_checks(output, True)
    prior = []
    prior_path = output / "prior_attempts.json"
    if prior_path.exists():
        for entry in read(prior_path)["attempts"]:
            item = request_checks(Path(entry["directory"]), False)
            assert item["physical_requests"] == entry["physical_generation_requests"]
            prior.append(item)
    generation_total = generation["physical_requests"] + sum(r["physical_requests"] for r in prior)
    assert generation["physical_requests"] <= 128 and generation_total <= 144
    assert analysis["generation_and_judging_cost"]["study_physical_generation_requests"] == generation_total
    judge_starts, judge_ends = {}, {}
    for r in rows(output / "judge_requests.jsonl"):
        target = judge_starts if r["event"] == "request_start" else judge_ends if r["event"] == "request_end" else None
        assert target is not None and r["request_id"] not in target
        target[r["request_id"]] = r
    assert judge_starts.keys() == judge_ends.keys() and len(judge_starts) <= 160
    for rid, start in judge_starts.items():
        assert start["sdk_max_retries"] == 0 and digest(start["payload"]) == start["payload_sha256"]
        assert all(start["payload"][k] == v for k, v in dict(model="gpt-6-luna", max_tokens=512, temperature=0).items())
        assert judge_ends[rid]["success"] is True and judge_ends[rid]["label"] == start["label"]
    judge_usage = usage(r["response"].get("usage") for r in judge_ends.values())
    target = analysis["generation_and_judging_cost"]["judging"]
    assert target["physical_judge_requests"] == len(judge_starts) and target["physical_usage"] == judge_usage
    sessions_start, sessions_end = {}, {}
    for r in rows(output / "service_sessions.jsonl"):
        target = sessions_start if r["event"] == "start" else sessions_end if r["event"] == "end" else None
        assert target is not None and r["session_id"] not in target
        target[r["session_id"]] = r
    assert sessions_start.keys() == sessions_end.keys(), "Owned GPU service must be settled"
    seconds = sum(r["occupied_seconds"] for r in sessions_end.values())
    assert seconds <= cfg["gpu_limit_seconds"]
    assert compare_float(analysis["generation_and_judging_cost"]["gpu"]["settled_gpu_occupied_seconds"], seconds)
    assert analysis["generation_and_judging_cost"]["all_budgets_respected"] is True
    assert analysis["generation_and_judging_cost"]["generation"]["physical_usage"] == generation["usage"]
    mechanism = analysis["source_mechanism_review"]
    source_gate_audit = {}
    verified = defaultdict(list)
    if mechanism["status"] == "review_supplied":
        seen = set()
        for entry in mechanism["reviews"]:
            key = entry["sample_id"], entry["arm"]
            assert key not in seen and key in expected and key[1] in ("B", "C", "D")
            seen.add(key)
            flags = ("source_images_reviewed", "verified_reading_repair", "solely_format_change", "answer_leakage", "same_question_scope")
            assert all(type(entry.get(flag)) is bool for flag in flags)
            assert isinstance(entry["evidence_note"], str) and entry["evidence_note"].strip()
            assert entry["reviewed_pages"] and set(entry["reviewed_pages"]).issubset(by_id[key[0]]["pages_for_qa"])
            if entry["verified_reading_repair"]:
                assert hist(by_id[key[0]]) == 0 and score[key[0], "A"] == 0 and score[key] == 1
                assert entry["source_images_reviewed"] and entry["same_question_scope"]
                assert not entry["solely_format_change"] and not entry["answer_leakage"]
                assert all(result[key[0], arm]["execution_status"] == "success" for arm in ("A", key[1]))
                verified[key[1]].append(key[0])
    for arm in ("B", "C"):
        target = analysis["oracle_gate_results"][arm]
        assert target["numerical_gate_passed"] == numerical_gates[arm]
        source_pass = None if mechanism["status"] == "pending" else (
            len(verified[arm]) >= 4 and len({by_id[sid]["pdf_sha256"] for sid in verified[arm]}) >= 3)
        assert mechanism["oracle_arms"][arm]["verified_repair_ids"] == verified[arm]
        assert target["source_mechanism_gate_passed"] is source_pass
        eligible = False if not numerical_gates[arm] else source_pass
        assert target["training_eligible"] is eligible
        source_gate_audit[arm] = dict(source_mechanism_gate_passed=source_pass, verified_repair_ids=verified[arm], training_eligible=eligible)
    eligible_values = [entry["training_eligible"] for entry in source_gate_audit.values()]
    any_eligible = True if True in eligible_values else None if None in eligible_values else False
    expected_decision = ("eligible_to_consider_independent_training_study" if any_eligible is True else
                         "source_review_required_before_training" if any_eligible is None else "stop_this_direction_change_direction")
    assert analysis["decision"] == expected_decision and analysis["any_oracle_training_eligible"] is any_eligible
    return dict(experiment="T035", status="PASS", reviewer="/root/t035_data", independent=True,
                description="Independent local recomputation; no evaluator/model/analysis functions imported, no new grades assigned.",
                guard="No new predictions, judgments or model journals were opened before complete analysis.json existed.",
                plan_sha256=ph, analysis_sha256=sha(analysis_path), complete_valid_scores=128,
                aggregate=aggregates, contrasts=contrasts, intervention_diagnosis=diagnoses,
                independently_recomputed_numerical_gates=numerical_gates,
                source_gate_audit=source_gate_audit, decision=expected_decision,
                source_gate_note="Existing qualitative review classifications were audited against the score/plan constraints; no new benchmark labels were assigned.",
                frozen_source_resource_checks=frozen_count, protected_old_scientific_assets_checked=len(protected),
                plan_image_occurrences_checked=input_checks,
                generation=generation, prior_generation=prior, study_generation_requests=generation_total,
                judge_requests=len(judge_starts), judge_usage=judge_usage, owned_gpu_occupied_seconds=seconds,
                output_sha256={str(p):sha(p) for p in (output/"plan.json", output/"analysis.json", output/"judgments.jsonl", output/"requests.jsonl", output/"judge_requests.jsonl")},
                model_api_calls=0, gpu_calls=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    destination = args.output / "independent_review.json"
    if destination.exists() and not args.overwrite:
        raise FileExistsError("Independent review already exists; explicit overwrite required")
    report = analyze(args.output)
    destination.write_text(json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(status=report["status"], path=str(destination), aggregate=report["aggregate"],
                         numerical_gates=report["independently_recomputed_numerical_gates"])))


if __name__ == "__main__":
    main()
