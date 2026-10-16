"""Strict, model-free structural audit of completed T015 trajectories.

This audits payload provenance and intervention validity, never accuracy. It
must run after all writers stop. Safety normalizations (for example a search
request at budget zero) are reported separately from malformed JSON/schema.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.t015.controllers import _extract_object

POLICIES = ("fixed", "operator", "generic", "claims")
ARMS = {"fixed": ("F0", "F1"), "operator": ("O0", "O1"),
        "generic": ("G1",), "claims": ("C1",)}
SAFE_NORMALIZATIONS = {
    "search_unavailable", "premature_abstention", "clipped_to_page_budget",
    "removed_pages_from_stopping_decision", "deduplicated_current_support",
    "removed_invalid_or_duplicate_page", "unvisited_support_citation",
}
SCHEMA_FIELDS = {"action", "next_pages", "current_support", "coverage_complete",
                 "unresolved_requirements", "remaining_risk", "rationale", "uncertainty_reason"}
FORBIDDEN_INPUT_KEYS = {"ground_truth", "gold", "evidence_pages", "answerability",
                        "is_na", "is_notanswerable_gt", "answer", "gt_answer"}


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        raise ValueError(f"Missing {path}")
    content = path.read_text(encoding="utf-8")
    if content and not content.endswith("\n"):
        raise ValueError(f"No terminal newline in {path}; writer may still be active/truncated")
    rows = [json.loads(line) for line in content.splitlines() if line.strip()]
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Non-object row in {path}")
    return rows


def unique_rows(rows: list[dict], label: str) -> dict[str, dict]:
    result = {}
    for row in rows:
        sid = row.get("sample_id")
        if not isinstance(sid, str) or not sid or sid in result:
            raise ValueError(f"Missing/duplicate sample_id in {label}: {sid!r}")
        result[sid] = row
    return result


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schema_valid(obj: Any) -> bool:
    if not isinstance(obj, dict) or not SCHEMA_FIELDS.issubset(obj):
        return False
    if obj["action"] not in ("answer", "search", "abstain") or not isinstance(obj["coverage_complete"], bool):
        return False
    if not all(isinstance(obj[key], list) for key in ("next_pages", "current_support", "unresolved_requirements", "remaining_risk")):
        return False
    if not isinstance(obj["rationale"], str) or not isinstance(obj["uncertainty_reason"], str):
        return False
    if any(not isinstance(value, str) for value in obj["unresolved_requirements"]):
        return False
    for key, field in (("current_support", "fact"), ("remaining_risk", "reason")):
        if any(not isinstance(row, dict) or not isinstance(row.get("page"), int)
               or isinstance(row.get("page"), bool) or row["page"] < 1
               or not isinstance(row.get(field), str) for row in obj[key]):
            return False
    return True


def forbidden_paths(obj: Any, prefix: str = "") -> list[str]:
    result = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            name = f"{prefix}.{key}" if prefix else key
            if key in FORBIDDEN_INPUT_KEYS:
                result.append(name)
            result.extend(forbidden_paths(value, name))
    elif isinstance(obj, list):
        for index, value in enumerate(obj):
            result.extend(forbidden_paths(value, f"{prefix}[{index}]"))
    return result


def audit_run(
    results_dir: Path,
    *,
    expected_n: int,
    samples_file: Path = ROOT / "data/MMLongBench/samples.json",
    documents: Path = ROOT / "data/MMLongBench/documents",
    pagecache: Path = Path("/home/yzx/doct/artifacts/pagecache/dpi150"),
    max_invalid_controller_rate: float = 0.05,
    max_finish_length_rate: float = 0.05,
    max_raw_unvisited_support_rate: float = 0.10,
    max_final_parse_invalid_rate: float = 0.05,
    verify_pdf: bool = True,
    progress_callback=None,
) -> dict:
    """Return an audit report; failures are explicit and never silently repaired."""
    results_dir = Path(results_dir).resolve()
    failures, quality_failures, files, policies = [], [], {}, {}
    report = {
        "status": "failed", "results_dir": str(results_dir), "expected_n": expected_n,
        "accuracy_examined": False, "thresholds": {
            "invalid_controller_rate_max": max_invalid_controller_rate,
            "finish_length_rate_max": max_finish_length_rate,
            "raw_unvisited_support_event_rate_max": max_raw_unvisited_support_rate,
            "normalized_unvisited_support_citations_max": 0,
            "final_parse_invalid_rate_max": max_final_parse_invalid_rate,
        }, "policies": policies, "files": files, "failures": failures,
        "quality_status": "unknown", "quality_failures": quality_failures,
        "limitations": [
            "The runner stores image hashes/order and the citation rule; individual image-label text is not separately persisted.",
            "This audit verifies recorded mappings against rendered PDF page hashes when verify_pdf=true; it does not inspect factual correctness.",
            "Budget/abstention safety normalizations are not invalid JSON interventions; endpoint validity is audited independently.",
        ],
    }

    def require(condition: Any, message: str) -> None:
        if not condition:
            failures.append(message)

    def quality_require(condition: Any, message: str) -> None:
        if not condition:
            quality_failures.append(message)

    try:
        manifest_path = results_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        files["manifest"] = {"path": str(manifest_path), "sha256": sha256(manifest_path)}
        ids = manifest.get("selected_sample_ids")
        require(isinstance(ids, list) and len(ids) == expected_n and len(set(ids)) == expected_n,
                "Manifest cohort IDs/count are invalid or incomplete")
        require(manifest.get("n_samples") == expected_n, "Manifest n_samples disagrees with expected count")
        require(manifest.get("budget") == {"qa_rounds": 3, "controller_calls": 3,
                "page_schedule": [5, 7, 9], "max_candidates": 30, "consolidation_on_calls": 1},
                "Manifest budget differs from frozen 3-round 5/7/9 protocol")
        require(manifest.get("thinking") is False and manifest.get("document_summary") == ""
                and manifest.get("page_text") == "", "Manifest inference context differs from protocol")
        require(manifest.get("common_reader_observations") == "identical QA inputs reuse one recorded prediction across policies",
                "Manifest lacks the shared-reader-observation control")
        benchmark = json.loads(samples_file.read_text())
        index_map = manifest.get("sample_id_to_index", {})
        require(set(index_map) == set(ids or []), "Manifest benchmark-index map does not match cohort")
        expected = set(ids or [])
        metadata = {}
        for sid, index in index_map.items():
            require(isinstance(index, int) and not isinstance(index, bool) and 0 <= index < len(benchmark),
                    f"Invalid benchmark index: {sid}")
            if isinstance(index, int) and 0 <= index < len(benchmark):
                require(sid == f"mmlb-{index:04d}", f"Noncanonical benchmark ID: {sid}")
                metadata[sid] = benchmark[index]
        image_hashes: dict[tuple[str, int], str] = {}
        shared_observations, first_round_inputs = {}, {}

        def verified_image_hash(doc_id: str, page: int) -> str:
            key = (doc_id, page)
            if key not in image_hashes:
                cached = pagecache / Path(doc_id).stem / f"page_{page:04d}.png"
                actual = sha256(cached)
                if verify_pdf:
                    import fitz
                    with fitz.open(str(documents / doc_id)) as pdf:
                        if not 1 <= page <= pdf.page_count:
                            raise ValueError(f"PDF page out of range: {doc_id}/{page}")
                        rendered = pdf.load_page(page - 1).get_pixmap(dpi=150).tobytes("png")
                    if hashlib.sha256(rendered).hexdigest() != actual:
                        raise ValueError(f"Cached image differs from actual PDF page: {doc_id}/{page}")
                image_hashes[key] = actual
            return image_hashes[key]

        for policy in POLICIES:
            path = results_dir / f"{policy}_traces.jsonl"
            traces = unique_rows(read_rows(path), str(path))
            files[policy] = {"path": str(path), "sha256": sha256(path), "rows": len(traces)}
            require(set(traces) == expected, f"{policy}: trace IDs differ from complete manifest cohort")
            counts, note_counts, stage_counts, length_by_stage = Counter(), Counter(), Counter(), Counter()
            for sid, trace in traces.items():
                if progress_callback:
                    progress_callback()
                prefix = f"{policy}/{sid}"
                source = metadata.get(sid)
                require(source is not None and trace.get("input") == source, f"{prefix}: benchmark identity/input mismatch")
                if source:
                    require(trace.get("doc_id") == source["doc_id"] and trace.get("question") == source["question"]
                            and trace.get("evidence_pages") == source["evidence_pages"], f"{prefix}: metadata identity mismatch")
                require(trace.get("policy") == policy and not trace.get("error") and not trace.get("calls_incomplete"),
                        f"{prefix}: error, incomplete calls, or wrong policy")
                rounds, calls = trace.get("rounds", []), trace.get("calls", [])
                require(len(rounds) == 3 and len(calls) == 7, f"{prefix}: expected 3 rounds and 7 model calls")
                require([c.get("stage") for c in calls] == ["qa", "controller"] * 3 + ["consolidation"],
                        f"{prefix}: wrong model-call sequence")
                if len(rounds) != 3 or len(calls) != 7:
                    continue
                first_terminal = None
                prior_pages = set()
                for i, state in enumerate(rounds):
                    label = f"{prefix}/round{i + 1}"
                    pages, decision = state.get("pages", []), state.get("decision", {})
                    qa, control = state.get("qa", {}), state.get("controller", {})
                    require(state.get("round") == i + 1 and len(pages) == [5, 7, 9][i], f"{label}: wrong page schedule")
                    require(pages == sorted(set(pages)) and prior_pages.issubset(pages), f"{label}: page order/growth invalid")
                    prior_pages = set(pages)
                    require(qa == calls[2 * i] and control == calls[2 * i + 1], f"{label}: round/calls copies differ")
                    require(qa.get("pages") == pages, f"{label}: QA page IDs differ from visited pages")
                    mapping = qa.get("image_mapping", [])
                    require([row.get("page") for row in mapping] == pages and len(mapping) == len(pages),
                            f"{label}: page/image mapping not one-to-one in the same order")
                    for item in mapping:
                        try:
                            require(item.get("sha256") == verified_image_hash(trace["doc_id"], item["page"]),
                                    f"{label}: image hash mismatch for PDF page {item.get('page')}")
                        except (OSError, ValueError, KeyError, ImportError) as exc:
                            failures.append(f"{label}: image verification failed: {exc}")
                    require("PDF PAGE" in qa.get("prompt", "") and "Printed page numbers" in qa.get("prompt", ""),
                            f"{label}: QA prompt lacks explicit PDF-index citation rule")
                    payload = ["docmemo-model", "qa", qa.get("prompt"), pages, mapping, 2048,
                               qa.get("seed"), "thinking_false_T0.1_top_p0.001_rep1.05"]
                    cache_key = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                    require(qa.get("cache_key") == cache_key, f"{label}: reader cache key differs from recorded request")
                    observation = shared_observations.setdefault(cache_key, {"raw": qa.get("raw"), "occurrences": 0})
                    require(observation["raw"] == qa.get("raw"), f"{label}: identical QA request produced different recorded observations")
                    observation["occurrences"] += 1
                    if i == 0:
                        prior_first = first_round_inputs.setdefault(sid, cache_key)
                        require(prior_first == cache_key, f"{label}: policies do not share the same initial reader observation")
                    require(isinstance(qa.get("physical_request"), bool) and isinstance(qa.get("cache_reused"), bool)
                            and qa["physical_request"] != qa["cache_reused"], f"{label}: missing/inconsistent physical/cache reader accounting")
                    require(state.get("qa_parse_valid") == qa.get("parse_valid"),
                            f"{label}: QA parse status copies disagree")
                    counts["qa_parse_invalid"] += qa.get("parse_valid") is not True
                    control_inputs = None
                    try:
                        control_inputs = json.loads(control["prompt"].split("INPUT JSON:\n", 1)[1])
                        require(not forbidden_paths(control_inputs), f"{label}: controller input contains GT label fields")
                        require(control_inputs.get("question") == trace["question"]
                                and control_inputs.get("qa_response") == qa.get("raw")
                                and control_inputs.get("visited_pages") == pages
                                and control_inputs.get("round_no") == i + 1
                                and control_inputs.get("budget_left") == 9 - len(pages),
                                f"{label}: controller input does not match its observed prefix")
                        remaining = [row["page"] for row in control_inputs.get("remaining_candidates", [])]
                        require(not set(remaining).intersection(pages) and len(remaining) == len(set(remaining)),
                                f"{label}: remaining candidates duplicate visited pages")
                        require(control_inputs.get("max_new_pages") == 2, f"{label}: control growth budget differs")
                        if i == 0:
                            require(control_inputs.get("previous_state") is None, f"{label}: unexpected initial memory")
                        else:
                            memory = control_inputs.get("previous_state") or {}
                            previous = rounds[i - 1]["decision"]
                            require(all(memory.get(key) == previous.get(key) for key in
                                    ("action", "current_support", "coverage_complete", "unresolved_requirements", "remaining_risk", "rationale", "uncertainty_reason")),
                                    f"{label}: previous-state memory is not the preceding prefix decision")
                    except (ValueError, KeyError, IndexError, TypeError) as exc:
                        remaining = []
                        failures.append(f"{label}: invalid controller-input record: {exc}")
                    raw_obj = _extract_object(control.get("raw", ""))
                    valid_schema = schema_valid(raw_obj)
                    counts["controller_calls"] += 1
                    counts["raw_schema_valid"] += valid_schema
                    counts["raw_schema_invalid"] += not valid_schema
                    status = decision.get("parser_status", "missing")
                    counts[f"parser_{status}"] += 1
                    notes = decision.get("parser_notes", [])
                    note_counts.update(notes)
                    if status == "ok":
                        counts["strict_ok"] += 1
                    elif notes and set(notes).issubset(SAFE_NORMALIZATIONS):
                        counts["safe_normalization"] += 1
                    else:
                        counts["other_repair_or_fallback"] += 1
                    for where, rows in (("raw", raw_obj.get("current_support", []) if isinstance(raw_obj, dict) else []),
                                        ("normalized", decision.get("current_support", []))):
                        bad = [row.get("page") for row in rows if isinstance(row, dict) and row.get("page") not in pages]
                        counts[f"unvisited_support_{where}"] += len(bad)
                        counts[f"unvisited_support_{where}_events"] += bool(bad)
                        if where == "normalized":
                            require(not bad, f"{label}: normalized decision cites unvisited support pages {bad}")
                    require(set(decision.get("next_pages", [])).issubset(remaining), f"{label}: next page outside remaining candidates")
                    require(len(decision.get("next_pages", [])) <= min(2, 9 - len(pages)), f"{label}: next-page budget exceeded")
                    require(decision.get("uncertainty_reason") != "confirmed_absent", f"{label}: budget misrepresented as confirmed absence")
                    if len(pages) == 9:
                        require(decision.get("action") != "search", f"{label}: normalized search survives at budget zero")
                        if decision.get("action") == "abstain":
                            require(decision.get("uncertainty_reason") in ("budget_exhausted", "unverified_support"),
                                    f"{label}: exhausted-budget abstention has wrong uncertainty reason")
                    if decision.get("action") in ("answer", "abstain") and first_terminal is None:
                        first_terminal = i + 1
                selected = trace.get("selected_round")
                expected_selected = 3 if policy == "fixed" else first_terminal or 3
                require(selected == expected_selected, f"{prefix}: endpoint does not match policy's terminal prefix")
                if not isinstance(selected, int) or not 1 <= selected <= 3:
                    failures.append(f"{prefix}: invalid selected round")
                    continue
                endpoint = rounds[selected - 1]
                require(trace.get("pages_used") == endpoint["pages"] and trace.get("collected_pages") == rounds[-1]["pages"],
                        f"{prefix}: endpoint page provenance differs")
                endpoint_raw = _extract_object(endpoint["controller"].get("raw", ""))
                # A safely normalized terminal abstention is legitimate; a
                # malformed answer decision cannot be a valid adaptive stop.
                if policy != "fixed":
                    normalized_endpoint = endpoint["decision"]
                    require(schema_valid(normalized_endpoint) and normalized_endpoint["action"] in ("answer", "abstain")
                            and not normalized_endpoint["next_pages"],
                            f"{prefix}: normalized selected endpoint has invalid terminal structure")
                    if normalized_endpoint.get("action") == "answer":
                        require(normalized_endpoint.get("coverage_complete") is True
                                and bool(normalized_endpoint.get("current_support"))
                                and not normalized_endpoint.get("unresolved_requirements")
                                and not normalized_endpoint.get("remaining_risk"),
                                f"{prefix}: normalized answer endpoint is internally inconsistent")
                    epnotes = set(endpoint["decision"].get("parser_notes", []))
                    endpoint_valid = schema_valid(endpoint_raw) and (endpoint["decision"].get("parser_status") == "ok"
                                    or bool(epnotes) and epnotes.issubset(SAFE_NORMALIZATIONS))
                    counts["selected_endpoint_calls"] += 1
                    counts["selected_endpoint_invalid"] += not endpoint_valid
                consolidation = calls[-1]
                expected_cons_source = f'Question: {trace["question"]}\n\nDocument-QA response:\n{endpoint["qa"]["raw"]}'
                require(consolidation.get("prompt", "").endswith(expected_cons_source),
                        f"{prefix}: consolidation does not use exactly the selected QA prefix")
                require(not consolidation.get("pages") and not consolidation.get("image_mapping"),
                        f"{prefix}: consolidation unexpectedly sees page images")
                require(trace.get("consolidation_parse_valid") == consolidation.get("parse_valid"),
                        f"{prefix}: consolidation parse status copies disagree")
                counts["consolidation_parse_invalid"] += consolidation.get("parse_valid") is not True
                for call in calls:
                    stage = call.get("stage", "missing")
                    stage_counts[stage] += 1
                    counts["logical_model_calls"] += 1
                    counts["physical_model_requests"] += call.get("physical_request") is True
                    counts["reader_cache_reuses"] += call.get("cache_reused") is True
                    if call.get("finish_reason") == "length":
                        length_by_stage[stage] += 1
                    require(call.get("finish_reason") in ("stop", "length"), f"{prefix}: unexpected finish reason {call.get('finish_reason')}")
                    require(isinstance(call.get("usage"), dict) and all(isinstance(call["usage"].get(key), int)
                            for key in ("prompt_tokens", "completion_tokens", "total_tokens")), f"{prefix}: missing call token usage")
            count = counts["controller_calls"]
            invalid_rate = counts["raw_schema_invalid"] / count if count else 1.
            raw_unvisited_rate = counts["unvisited_support_raw_events"] / count if count else 1.
            length_rate = sum(length_by_stage.values()) / sum(stage_counts.values()) if stage_counts else 1.
            quality_require(invalid_rate <= max_invalid_controller_rate, f"{policy}: invalid controller schema rate {invalid_rate:.3f} exceeds threshold")
            quality_require(length_rate <= max_finish_length_rate, f"{policy}: finish_length rate {length_rate:.3f} exceeds threshold")
            quality_require(raw_unvisited_rate <= max_raw_unvisited_support_rate,
                    f"{policy}: raw unvisited-support event rate {raw_unvisited_rate:.3f} exceeds threshold; inspect model citation behavior")
            qa_invalid_rate = counts["qa_parse_invalid"] / stage_counts["qa"] if stage_counts["qa"] else 1.
            cons_invalid_rate = counts["consolidation_parse_invalid"] / stage_counts["consolidation"] if stage_counts["consolidation"] else 1.
            endpoint_invalid_rate = counts["selected_endpoint_invalid"] / counts["selected_endpoint_calls"] if counts["selected_endpoint_calls"] else 0.
            quality_require(qa_invalid_rate <= max_final_parse_invalid_rate, f"{policy}: QA parse-invalid rate {qa_invalid_rate:.3f} exceeds threshold")
            quality_require(cons_invalid_rate <= max_final_parse_invalid_rate, f"{policy}: consolidation parse-invalid rate {cons_invalid_rate:.3f} exceeds threshold")
            quality_require(endpoint_invalid_rate <= max_invalid_controller_rate,
                    f"{policy}: selected-endpoint invalid rate {endpoint_invalid_rate:.3f} exceeds threshold")
            policies[policy] = {"n_traces": len(traces), "controller_counts": dict(counts),
                                "parser_notes": dict(note_counts), "raw_schema_invalid_rate": invalid_rate,
                                "raw_unvisited_support_event_rate": raw_unvisited_rate,
                                "qa_parse_invalid_rate": qa_invalid_rate,
                                "consolidation_parse_invalid_rate": cons_invalid_rate,
                                "selected_endpoint_invalid_rate": endpoint_invalid_rate,
                                "calls_by_stage": dict(stage_counts), "finish_length_by_stage": dict(length_by_stage),
                                "finish_length_rate": length_rate}
            for arm in ARMS[policy]:
                pred_path = results_dir / f"{arm}_predictions.jsonl"
                preds = unique_rows(read_rows(pred_path), str(pred_path))
                require(set(preds) == expected, f"{arm}: prediction IDs differ from complete manifest cohort")
                final_invalid = 0
                for sid, pred in preds.items():
                    trace = traces.get(sid, {})
                    require(pred.get("arm") == arm and pred.get("policy") == policy and not pred.get("error")
                            and not pred.get("calls_incomplete"), f"{arm}/{sid}: erroneous/incomplete prediction")
                    require(pred.get("input") == metadata.get(sid), f"{arm}/{sid}: prediction benchmark identity mismatch")
                    field = "final_answer_on" if arm.endswith("1") else "final_answer_off"
                    require(pred.get("final_answer") == trace.get(field),
                            f"{arm}/{sid}: final answer differs from trajectory")
                    require(pred.get("selected_round") == trace.get("selected_round")
                            and pred.get("pages_used") == trace.get("pages_used"), f"{arm}/{sid}: prediction leaks a different prefix")
                    final_invalid += pred.get("parse_valid") is not True or not str(pred.get("final_answer", "")).strip()
                    require(len(pred.get("calls", [])) == (7 if arm.endswith("1") else 6), f"{arm}/{sid}: prediction call budget differs")
                final_invalid_rate = final_invalid / len(preds) if preds else 1.
                quality_require(final_invalid_rate <= max_final_parse_invalid_rate,
                        f"{arm}: final parse-invalid rate {final_invalid_rate:.3f} exceeds threshold")
                files[arm] = {"path": str(pred_path), "sha256": sha256(pred_path), "rows": len(preds),
                              "final_parse_invalid": final_invalid, "final_parse_invalid_rate": final_invalid_rate,
                              "parse_failure_policy": "keep every prediction in the judged cohort; occasional formatting failures are method failures"}
        report["shared_reader_observations"] = {
            "unique_qa_requests": len(shared_observations),
            "logical_qa_calls": sum(row["occurrences"] for row in shared_observations.values()),
            "repeated_input_groups": sum(row["occurrences"] > 1 for row in shared_observations.values()),
            "rule": "identical recorded request must have byte-identical raw QA; cache savings are experimental controls, not method gains",
        }
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        failures.append(f"Audit input failure: {type(exc).__name__}: {exc}")
    report["status"] = "passed" if not failures else "failed"
    report["quality_status"] = "failed" if quality_failures else "passed" if not failures else "unknown"
    return report


def self_test() -> None:
    """Construct local fixtures to exercise leakage/mapping audit failures."""
    import tempfile
    from src.t015.controllers import build_prompt, parse_decision

    with tempfile.TemporaryDirectory(prefix="t015_audit_test_") as temporary:
        directory = Path(temporary)
        cache = directory / "cache"
        (cache / "sample").mkdir(parents=True)
        for page in range(1, 31):
            (cache / "sample" / f"page_{page:04d}.png").write_bytes(f"fake page {page}".encode())
        sample = {"doc_id": "sample.pdf", "question": "Which item?", "answer": "alpha", "evidence_pages": [1]}
        samples_path = directory / "samples.json"
        samples_path.write_text(json.dumps([sample]))
        sid = "mmlb-0000"
        manifest = {"n_samples": 1, "selected_sample_ids": [sid], "sample_id_to_index": {sid: 0},
                    "budget": {"qa_rounds": 3, "controller_calls": 3, "page_schedule": [5, 7, 9],
                               "max_candidates": 30, "consolidation_on_calls": 1},
                    "thinking": False, "document_summary": "", "page_text": "",
                    "common_reader_observations": "identical QA inputs reuse one recorded prediction across policies"}
        (directory / "manifest.json").write_text(json.dumps(manifest))
        for policy in POLICIES:
            rounds, calls, previous = [], [], None
            for index, count in enumerate((5, 7, 9)):
                pages = list(range(1, count + 1))
                mapping = [{"page": page, "sha256": sha256(cache / "sample" / f"page_{page:04d}.png")} for page in pages]
                qa = {"stage": "qa", "prompt": "PDF PAGE identifiers; Printed page numbers may differ.",
                      "raw": "<answer>alpha</answer>", "pages": pages, "image_mapping": mapping,
                      "seed": index, "parse_valid": True, "finish_reason": "stop",
                      "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30},
                      "physical_request": policy == "fixed", "cache_reused": policy != "fixed"}
                payload = ["docmemo-model", "qa", qa["prompt"], pages, mapping, 2048, index,
                           "thinking_false_T0.1_top_p0.001_rep1.05"]
                qa["cache_key"] = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
                raw_obj = {"action": "answer", "next_pages": [], "current_support": [{"page": 1, "fact": "Observed alpha."}],
                           "coverage_complete": True, "unresolved_requirements": [], "remaining_risk": [],
                           "rationale": "Direct support.", "uncertainty_reason": "none"}
                raw = json.dumps(raw_obj)
                decision = parse_decision(raw, list(range(count + 1, 31)), 9 - count, 2)
                prompt = build_prompt("generic" if policy == "fixed" else policy, sample["question"], qa["raw"], pages,
                                      [(page, "summary") for page in range(count + 1, 31)], 9 - count, index + 1,
                                      max_new_pages=2, previous_state=previous)
                control = {"stage": "controller", "prompt": prompt, "raw": raw, "pages": [], "image_mapping": [],
                           "finish_reason": "stop", "parse_valid": True, "physical_request": True,
                           "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}}
                calls += [qa, control]
                rounds.append({"round": index + 1, "pages": pages, "qa_parse_valid": True,
                               "decision": decision, "qa": qa, "controller": control})
                previous = decision
            selected = 3 if policy == "fixed" else 1
            endpoint = rounds[selected - 1]
            cons = {"stage": "consolidation", "prompt": f'Question: {sample["question"]}\n\nDocument-QA response:\n{endpoint["qa"]["raw"]}',
                    "raw": "<answer>alpha</answer>", "pages": [], "image_mapping": [], "parse_valid": True,
                    "finish_reason": "stop", "physical_request": True,
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10, "total_tokens": 30}}
            calls.append(cons)
            trace = {"sample_id": sid, "input": sample, "doc_id": sample["doc_id"], "question": sample["question"],
                     "evidence_pages": [1], "policy": policy, "rounds": rounds, "calls": calls, "selected_round": selected,
                     "pages_used": endpoint["pages"], "collected_pages": rounds[-1]["pages"],
                     "consolidation_parse_valid": True, "final_answer_off": "alpha", "final_answer_on": "alpha", "error": None}
            (directory / f"{policy}_traces.jsonl").write_text(json.dumps(trace) + "\n")
            for arm in ARMS[policy]:
                prediction = {"sample_id": sid, "input": sample, "arm": arm, "policy": policy,
                              "final_answer": "alpha", "selected_round": selected, "pages_used": endpoint["pages"],
                              "parse_valid": True, "calls": calls if arm.endswith("1") else calls[:-1]}
                (directory / f"{arm}_predictions.jsonl").write_text(json.dumps(prediction) + "\n")
        kwargs = dict(expected_n=1, samples_file=samples_path, pagecache=cache, verify_pdf=False)
        result = audit_run(directory, **kwargs)
        assert result["status"] == "passed", result["failures"]
        assert result["quality_status"] == "passed", result["quality_failures"]
        # One formatting failure must remain a judged sample, not masquerade
        # as a broken image/identity/prefix implementation.
        prediction_path = directory / "F0_predictions.jsonl"
        prediction = read_rows(prediction_path)[0]
        prediction["parse_valid"] = False
        prediction_path.write_text(json.dumps(prediction) + "\n")
        stochastic = audit_run(directory, **kwargs)
        assert stochastic["status"] == "passed" and stochastic["quality_status"] == "failed"
        assert not stochastic["failures"] and stochastic["quality_failures"]
        prediction["parse_valid"] = True
        prediction_path.write_text(json.dumps(prediction) + "\n")
        path = directory / "operator_traces.jsonl"
        trace = read_rows(path)[0]
        trace["calls"][-1]["prompt"] += "\nFuture response leaked here."
        path.write_text(json.dumps(trace) + "\n")
        result = audit_run(directory, **kwargs)
        assert result["status"] == "failed" and any("selected QA prefix" in error for error in result["failures"])
        trace["calls"][-1]["prompt"] = cons["prompt"]
        trace["rounds"][0]["qa"]["image_mapping"][0]["page"] = 25
        path.write_text(json.dumps(trace) + "\n")
        assert audit_run(directory, **kwargs)["status"] == "failed"
    print("T015 structural-audit no-model self-tests passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "research/results/T015/smoke")
    parser.add_argument("--expected-n", type=int, default=6)
    parser.add_argument("--samples-file", type=Path, default=ROOT / "data/MMLongBench/samples.json")
    parser.add_argument("--documents", type=Path, default=ROOT / "data/MMLongBench/documents")
    parser.add_argument("--pagecache", type=Path, default=Path("/home/yzx/doct/artifacts/pagecache/dpi150"))
    parser.add_argument("--max-invalid-controller-rate", type=float, default=.05)
    parser.add_argument("--max-finish-length-rate", type=float, default=.05)
    parser.add_argument("--max-raw-unvisited-support-rate", type=float, default=.10)
    parser.add_argument("--max-final-parse-invalid-rate", type=float, default=.05)
    parser.add_argument("--skip-pdf-render-verification", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    result = audit_run(args.results_dir, expected_n=args.expected_n, samples_file=args.samples_file,
                       documents=args.documents, pagecache=args.pagecache,
                       max_invalid_controller_rate=args.max_invalid_controller_rate,
                       max_finish_length_rate=args.max_finish_length_rate,
                       max_raw_unvisited_support_rate=args.max_raw_unvisited_support_rate,
                       max_final_parse_invalid_rate=args.max_final_parse_invalid_rate,
                       verify_pdf=not args.skip_pdf_render_verification)
    output = args.output or args.results_dir / "audit.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"status": result["status"], "quality_status": result["quality_status"],
                      "failures": len(result["failures"]), "quality_failures": len(result["quality_failures"]), "output": str(output)}))
    if result["failures"]:
        for failure in result["failures"][:20]:
            print(failure, file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
