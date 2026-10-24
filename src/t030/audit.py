"""Independent, model-free T030 preflight and saved-output audit.

Missing artifacts are PENDING, never PASS. This command does not generate data,
load a model, write a freeze, or contact an API. Relative manifest paths resolve
against the repository root, not the caller's working directory.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from src.t030 import core

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T030"
METHOD_FIELDS = {
    "actual_qa_images", "actual_qa_pages", "doc_id", "predicted_answer",
    "qa_question_used", "qa_raw", "question",
}
PRIVATE_KEYS = {
    "evaluation_only", "ground_truth", "original_input", "baseline_score",
    "baseline_score_record", "original_evidence", "historical_fact_review",
    "correct_records", "correct_program_answer", "draft_program_answer",
    "same_answer", "corruption_type", "binding_type", "stratum",
}


def resolve(path):
    path = Path(path)
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def private_keys(value):
    if isinstance(value, dict):
        return (set(value) & PRIVATE_KEYS) | set().union(
            *(private_keys(v) for v in value.values()), set())
    if isinstance(value, list):
        return set().union(*(private_keys(v) for v in value), set())
    return set()


class Audit:
    def __init__(self):
        self.checks = []
        self.summary = {}
        self.hashes = {}
        self.line_hashes = {}

    def check(self, name, errors=(), details=None):
        errors = list(errors)
        self.checks.append({"name": name, "status": "FAIL" if errors else "PASS",
                            "error_count": len(errors), "errors": errors[:20],
                            "details": details})

    def pending(self, name, reason):
        self.checks.append({"name": name, "status": "PENDING", "reason": str(reason)})

    def sha(self, path):
        path = resolve(path)
        if path not in self.hashes:
            h = hashlib.sha256()
            with path.open("rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(block)
            self.hashes[path] = h.hexdigest()
        return self.hashes[path]

    def rows(self, path):
        data = resolve(path).read_bytes()
        if data and not data.endswith(b"\n"):
            raise ValueError("unterminated JSONL: " + str(path))
        return [json.loads(line) for line in data.splitlines() if line.strip()]

    def bound_file(self, ref):
        path = resolve(ref["path"])
        if self.sha(path) != ref["sha256"]:
            raise ValueError("file hash differs: " + str(path))
        if "line" in ref:
            if path not in self.line_hashes:
                self.line_hashes[path] = [hashlib.sha256(line.rstrip(b"\r\n")).hexdigest()
                                          for line in path.open("rb")]
            line = ref["line"]
            if type(line) is not int or not 1 <= line <= len(self.line_hashes[path]):
                raise ValueError("invalid source line: " + str(path))
            if self.line_hashes[path][line - 1] != ref["line_sha256"]:
                raise ValueError("source line hash differs: " + str(path))
        return path

    def section(self, name, fn):
        try:
            return fn()
        except Exception as exc:
            self.check(name, [f"{type(exc).__name__}: {exc}"])
            return None

    def result(self):
        counts = Counter(c["status"] for c in self.checks)
        status = "FAIL" if counts["FAIL"] else "PENDING" if counts["PENDING"] else "PASS"
        return {"schema_version": "T030_independent_audit_v1", "status": status,
                "model_calls": 0, "judge_calls": 0, "checks_by_status": dict(counts),
                "checks": self.checks, "summary": self.summary,
                "limitations": ["Does not judge visual factual correctness or scientific novelty.",
                                "Preflight cannot certify requests that have not executed."]}


def audit_cases(audit, path):
    if not resolve(path).is_file():
        audit.pending("cases", path)
        return []
    cases = audit.rows(path)
    identity, sources, boundaries = [], [], []
    ids, samples, docs, hashes = set(), set(), defaultdict(set), defaultdict(set)
    for case in cases:
        cid = str(case.get("case_id"))
        try:
            if cid in ids:
                raise ValueError("duplicate case_id")
            ids.add(cid)
            if case["sample_id"] in samples:
                raise ValueError("the same question appears more than once")
            samples.add(case["sample_id"])
            if cid != case["sample_id"] + ":" + case["source_method"]:
                raise ValueError("case/sample/source identity differs")
            if case["split"] not in {"dev", "confirm"}:
                raise ValueError("unknown split")
            method, evaluation = case["method_input"], case["evaluation_only"]
            original = evaluation["original_input"]
            if not (case["doc_id"] == method["doc_id"] == original["doc_id"]):
                raise ValueError("document identity differs")
            if method["question"] != original["question"]:
                raise ValueError("original question differs")
            if digest(method) != case["method_input_sha256"]:
                raise ValueError("method_input hash differs")
            score = evaluation["baseline_score_record"]
            if evaluation["baseline_score"] != score["score"] or score["score"] not in (0, 1):
                raise ValueError("baseline score differs from saved score")
            if score.get("execution_failure") is not False or score.get("unresolved_judge") is not False:
                raise ValueError("case is an execution failure or has an unresolved score")
            if score["sample_id"] != case["sample_id"] or score.get("method", score.get("arm")) != case["source_method"]:
                raise ValueError("saved score source identity differs")
            if score["predicted_answer"] != method["predicted_answer"]:
                raise ValueError("baseline final answer differs from saved scored final")
            if score["raw_result"]["ground_truth"] != original["answer"]:
                raise ValueError("evaluation-only reference differs from original judge input")
            docs[case["split"]].add(case["doc_id"])
            hashes[case["split"]].add(case["pdf_sha256"])
        except Exception as exc:
            identity.append(f"{cid}: {exc}")
            continue
        if set(method) != METHOD_FIELDS or private_keys(method):
            boundaries.append(f"{cid}: method_input is not the public allowlist")
        try:
            provenance = case["provenance"]
            self_pdf = audit.bound_file(provenance["pdf"])
            if audit.sha(self_pdf) != case["pdf_sha256"]:
                raise ValueError("PDF identity differs")
            for source in provenance["source_files"]:
                audit.bound_file(source)
            trace = json.loads(audit.bound_file(provenance["trace"]).read_text())
            events = trace["trace"]
            image_event = next(e for e in events if e.get("event") == "qa_images")
            input_event = next(e for e in events if e.get("event") == "qa_input")
            raw_event = next(e for e in events if e.get("event") == "qa_raw")
            images, pages = method["actual_qa_images"], method["actual_qa_pages"]
            if not 1 <= len(images) <= 6 or len(images) != len(pages) or len(set(pages)) != len(pages):
                raise ValueError("actual QA must contain 1..6 unique ordered pages")
            if any(type(p) is not int or p < 1 for p in pages):
                raise ValueError("invalid physical page")
            image_hashes = []
            for image in images:
                audit.bound_file(image)
                image_hashes.append(image["sha256"])
            if [im["physical_page"] for im in images] != pages:
                raise ValueError("image physical page order differs")
            if pages != image_event["image_physical_pages"] or pages != input_event["image_physical_pages"]:
                raise ValueError("pages differ from complete first actual QA")
            if image_hashes != image_event["image_sha256"]:
                raise ValueError("images differ from original QA bytes/order")
            if method["qa_raw"] != raw_event["raw_content"]:
                raise ValueError("QA raw differs from saved trace")
            if method["qa_question_used"] != input_event["question_used"]:
                raise ValueError("QA question differs from saved trace")
            if trace.get("sample_id") != case["sample_id"]:
                raise ValueError("trace sample identity differs")
            if provenance.get("page_truncation") is not False:
                raise ValueError("candidate truncates source pages")
            if provenance.get("new_model_calls") != 0 or provenance.get("new_judge_calls") != 0:
                raise ValueError("candidate selection used new model/judge calls")
        except Exception as exc:
            sources.append(f"{cid}: {exc}")
    overlap = sorted(docs["dev"] & docs["confirm"])
    hash_overlap = sorted(hashes["dev"] & hashes["confirm"])
    if overlap or hash_overlap:
        identity.append(f"dev/confirm PDF overlap: names={overlap}, hashes={hash_overlap}")
    if not cases or not docs["dev"] or not docs["confirm"]:
        identity.append("both nonempty document splits are required")
    audit.check("case_identity_and_document_split", identity)
    audit.check("case_public_input_allowlist", boundaries)
    audit.check("case_original_sources_and_actual_images", sources)
    audit.summary["cases"] = {
        "path": str(resolve(path)), "sha256": audit.sha(path), "count": len(cases),
        "split_counts": dict(Counter(c["split"] for c in cases)),
        "documents_by_split": {s: len(v) for s, v in docs.items()},
        "source_counts": dict(Counter(c["source_run"] + "/" + c["source_method"] for c in cases)),
        "strata": dict(Counter(c["split"] + "/" + c["stratum"] for c in cases)),
        "scope": "Documents are T030 split-disjoint; historical dataset use is not ruled out.",
    }
    return cases


def program_answer(records, program):
    """Independent integer evaluator, deliberately not a generator helper."""
    by_id = {r["id"]: r for r in records}
    values = [int(str(by_id[sid]["value"])) for sid in program["record_ids"]]
    if program["op"] == "sum":
        return sum(values)
    if program["op"] == "difference" and len(values) == 2:
        return values[0] - values[1]
    raise ValueError("unsupported synthetic program")


def audit_synthetic(audit, directory):
    directory = resolve(directory)
    paths = {(condition, split): directory / f"{condition}_{suffix}.jsonl"
             for condition in ("ordinary", "intervention")
             for split, suffix in (("train", "data"), ("val", "val"))}
    missing = [str(p) for p in paths.values() if not p.is_file()]
    if missing:
        audit.pending("synthetic_training", ", ".join(missing))
        return
    datasets = {key: audit.rows(path) for key, path in paths.items()}
    targets, balances, programs, prompts, source_errors = [], [], [], [], []
    manifest_path = core.ART / "synthetic/sources.jsonl"
    if not manifest_path.is_file():
        audit.pending("synthetic_source_manifest", manifest_path)
        source_by_id = {}
    else:
        source_rows = audit.rows(manifest_path)
        source_by_id = {s["source_id"]: s for s in source_rows}
        if len(source_rows) != 152 or len(source_by_id) != len(source_rows):
            source_errors.append("source manifest must contain 152 unique sources")
    indexed = {}
    stats = {}
    for (condition, split), rows in datasets.items():
        expected = 256 if split == "train" else 48
        if len(rows) != expected:
            balances.append(f"{condition}/{split}: expected {expected}, got {len(rows)}")
        index = {}
        for row in rows:
            rid = str(row.get("id"))
            try:
                meta = row["metadata"]
                mode = meta["output_mode"]
                if type(meta["clean"]) is not bool or type(meta["same_answer"]) is not bool:
                    raise ValueError("clean/same_answer must be Boolean labels")
                key = (row["source_id"], mode)
                if key in index:
                    raise ValueError("duplicate source/mode")
                index[key] = row
                if row["condition"] != condition + "_data" or meta["split"] != split or mode not in {"patch", "rewrite"}:
                    raise ValueError("condition/split/mode identity differs")
                image = resolve(row["image_path"])
                if audit.sha(image) != meta["image_sha256"]:
                    raise ValueError("image hash differs")
                if "MMLongBench" in str(image) or "pagecache" in str(image):
                    raise ValueError("training image points to evaluation data")
                draft = core.canonical(meta["draft"])
                correct = core.canonical(meta["correct_records"])
                pages = meta.get("pages", [1])
                answer = json.loads(row["answer"])
                actual = core.apply_output(draft, answer, mode, pages)
                if actual != correct:
                    raise ValueError("target does not restore exact correct records")
                if bool(meta["clean"]) != (draft == correct):
                    raise ValueError("clean label differs from exact ledger identity")
            except Exception as exc:
                targets.append(f"{condition}/{split}/{rid}: {exc}")
                continue
            try:
                table = meta["table"]
                flat_values = [v for row_values in table["values"] for v in row_values]
                if len(table["entities"]) != 4 or len(table["years"]) != 3 or len(set(flat_values)) != 12:
                    raise ValueError("source table dimensions/distinct values differ")
                for record in correct:
                    i = table["entities"].index(record["entity"])
                    j = table["years"].index(record["time"])
                    if int(record["value"]) != table["values"][i][j]:
                        raise ValueError("correct record value differs from rendered source cell")
                    if record["metric"] != table["metric"] or record["unit"] != table["unit"] or record["page"] != 1:
                        raise ValueError("correct record source attributes differ")
                if source_by_id:
                    source = source_by_id[row["source_id"]]
                    if digest(source) != meta["source_manifest_sha256"]:
                        raise ValueError("source manifest row hash differs")
                    for field in ("split", "source_seed", "question", "pages", "correct_records",
                                  "program", "clean", "render_kind", "table", "target_cells", "image_sha256"):
                        if source[field] != meta[field]:
                            raise ValueError("source manifest field differs: " + field)
                    if source["image_path"] != row["image_path"]:
                        raise ValueError("source manifest image path differs")
            except Exception as exc:
                source_errors.append(f"{condition}/{split}/{rid}: {exc}")
            try:
                ca = program_answer(correct, meta["program"])
                da = program_answer(draft, meta["program"])
                if ca != meta["correct_program_answer"] or da != meta["draft_program_answer"]:
                    raise ValueError("program answer metadata differs")
                if bool(meta["same_answer"]) != (ca == da):
                    raise ValueError("same-answer label differs from independent calculation")
                if meta["clean"] is False and ca == da and draft == correct:
                    raise ValueError("answer-invariant corruption is not a corruption")
            except Exception as exc:
                programs.append(f"{condition}/{split}/{rid}: {exc}")
            try:
                expected_prompt = core.repair_prompt(meta["question"], draft, mode, pages)
                if row["prompt"] != expected_prompt:
                    raise ValueError("prompt is not reconstructed public repair input")
            except Exception as exc:
                prompts.append(f"{condition}/{split}/{rid}: {exc}")
        indexed[(condition, split)] = index
        stats[condition + "/" + split] = {
            "path": str(paths[(condition, split)]), "sha256": audit.sha(paths[(condition, split)]),
            "rows": len(rows), "sources": len({r["source_id"] for r in rows}),
            "clean": sum(bool(r["metadata"]["clean"]) for r in rows),
            "modes": dict(Counter(r["metadata"]["output_mode"] for r in rows)),
            "corruption_types": dict(Counter(r["metadata"]["corruption_type"] for r in rows)),
            "answer_invariant_corrupt": sum(not r["metadata"]["clean"] and r["metadata"]["same_answer"] for r in rows),
        }
    for split in ("train", "val"):
        ordinary, intervention = indexed[("ordinary", split)], indexed[("intervention", split)]
        if ordinary.keys() != intervention.keys():
            balances.append(split + ": condition source/mode keys differ")
        for key in ordinary.keys() & intervention.keys():
            left, right = ordinary[key], intervention[key]
            lm, rm = left["metadata"], right["metadata"]
            for field in ("image_sha256", "clean", "question", "correct_records", "program", "source_seed", "render_kind", "table"):
                if lm.get(field) != rm.get(field):
                    balances.append(f"{split}/{key}: paired source field differs: {field}")
            if left["image_path"] != right["image_path"]:
                balances.append(f"{split}/{key}: paired source image path differs")
        for condition in ("ordinary", "intervention"):
            index = indexed[(condition, split)]
            source_modes = defaultdict(set)
            for source, mode in index:
                source_modes[source].add(mode)
            if any(modes != {"patch", "rewrite"} for modes in source_modes.values()):
                balances.append(f"{condition}/{split}: each source must appear in both modes")
            for source, modes in source_modes.items():
                if modes != {"patch", "rewrite"}:
                    continue
                patch = index[(source, "patch")]["metadata"]
                rewrite = index[(source, "rewrite")]["metadata"]
                if {k: v for k, v in patch.items() if k != "output_mode"} != {
                        k: v for k, v in rewrite.items() if k != "output_mode"}:
                    balances.append(f"{condition}/{split}/{source}: output modes have different examples")
    for condition in ("ordinary", "intervention"):
        train, val = datasets[(condition, "train")], datasets[(condition, "val")]
        for label, values in (("source IDs", lambda r: r["source_id"]),
                              ("images", lambda r: r["metadata"]["image_sha256"]),
                              ("source seeds", lambda r: r["metadata"]["source_seed"])):
            if {values(r) for r in train} & {values(r) for r in val}:
                balances.append(condition + ": train/val share " + label)
    if not stats.get("intervention/train", {}).get("answer_invariant_corrupt"):
        programs.append("intervention training has no nontrivial same-answer corruption")
    audit.check("synthetic_exact_target_application", targets)
    audit.check("synthetic_source_mode_clean_matching_and_split", balances)
    audit.check("synthetic_same_answer_independent_recalculation", programs)
    audit.check("synthetic_prompt_allowlist_reconstruction", prompts)
    audit.check("synthetic_correct_records_bound_to_source_cells", source_errors)
    audit.summary["synthetic"] = stats


def audit_freeze(audit, path):
    if not resolve(path).is_file():
        audit.pending("freeze", path)
        return
    frozen = json.loads(resolve(path).read_text())
    sources = frozen.get("sources", frozen.get("source_hashes"))
    if not isinstance(sources, dict) or not sources:
        audit.check("frozen_source_hashes", ["nonempty sources mapping is required"])
        return
    errors, missing = [], []
    if frozen.get("files") != sources:
        errors.append("sources/files mappings differ")
    for source, expected in sources.items():
        source = resolve(source)
        expected = expected.get("sha256") if isinstance(expected, dict) else expected
        if not source.is_file():
            missing.append(str(source))
        elif audit.sha(source) != expected:
            errors.append(str(source))
    audit.check("frozen_source_hashes", errors, {"sources": len(sources), "relative_path_root": str(ROOT)})
    if missing:
        audit.pending("frozen_sources_not_generated", missing)
    covered = {resolve(p) for p in sources}
    required = {ROOT / "src/t030" / name for name in ("core.py", "runtime.py", "synth.py", "train.py")}
    required.update({ROOT / "evaluation/evaluate_responses.py", OUT / "case_candidates.jsonl",
                     ROOT / "research/protocols/T030_binding_repair_pilot.md"})
    required.update(OUT / "training" / name for name in (
        "ordinary_data.jsonl", "intervention_data.jsonl", "ordinary_val.jsonl", "intervention_val.jsonl"))
    absent = sorted(str(p) for p in required - covered)
    if absent:
        absent_existing = [p for p in absent if Path(p).is_file()]
        audit.check("freeze_execution_source_coverage", absent_existing)
        not_generated = [p for p in absent if not Path(p).is_file()]
        if not_generated:
            audit.pending("freeze_sources_not_generated", not_generated)
    else:
        audit.check("freeze_execution_source_coverage")
    audit.summary["freeze"] = {"path": str(resolve(path)), "sha256": audit.sha(path)}


def audit_runtime_boundary(audit, path, cases):
    if not resolve(path).is_file():
        audit.pending("runtime_public_input_boundary", path)
        return
    if not cases:
        audit.pending("runtime_public_input_boundary", "No cases available for public-input replay")
        return
    # Import is safe: runtime has no top-level torch/model loading. Its Engine is
    # replaced below before any orchestration function is called.
    spec = importlib.util.spec_from_file_location("src.t030._audit_runtime", resolve(path))
    runtime = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runtime)
    errors = []
    sentinel = "T030_EVALUATION_ONLY_SENTINEL_DO_NOT_INCLUDE_78243"
    if set(runtime.PUBLIC_FIELDS) != METHOD_FIELDS:
        errors.append("runtime public field allowlist differs")
    for case in cases:
        try:
            expected = {k: copy.deepcopy(case["method_input"][k]) for k in METHOD_FIELDS}
            polluted = copy.deepcopy(case)
            polluted["evaluation_only"] = {"ground_truth": sentinel, "baseline_score": sentinel}
            polluted["stratum"] = sentinel
            polluted["method_input"]["ground_truth"] = sentinel
            if runtime.public_case(polluted) != expected:
                raise ValueError("public_case retained a private field or changed public input")
            extract = (core.EXTRACT_PROMPT + "\nOriginal question: " + expected["question"] +
                       "\nSaved final answer:\n" + expected["predicted_answer"] +
                       "\nSaved QA raw (last 24000 characters):\n" + expected["qa_raw"][-24000:])
            if runtime.build_extract_prompt(polluted) != extract or sentinel in extract:
                raise ValueError("extract prompt is not the public transcription input")
            for mode in ("patch", "rewrite"):
                actual = runtime.build_repair_prompt(polluted, [], mode)
                expected_prompt = core.repair_prompt(expected["question"], [], mode, expected["actual_qa_pages"])
                if actual != expected_prompt or sentinel in actual:
                    raise ValueError("repair prompt contains private metadata")
        except Exception as exc:
            errors.append(f"{case['case_id']}: {exc}")
    audit.check("runtime_public_input_dynamic_sentinel", errors, {"cases": len(cases)})

    fixture = copy.deepcopy(cases[0])
    fixture["evaluation_only"] = {"ground_truth": sentinel}
    fixture["method_input"]["predicted_answer"] = "ORIGINAL_ANSWER_FOR_AUDIT"
    fixture["method_input_sha256"] = digest(fixture["method_input"])
    page = fixture["method_input"]["actual_qa_pages"][0]
    draft = core.canonical([dict(id="r0", entity="A", time="2020", metric="M",
                                value="10", unit="units", page=page, evidence="Saved draft quote")])
    execution_errors = []
    scenarios = ("noop", "source_only", "changed", "invalid_repair", "truncated_repair", "invalid_merge", "draft_error")
    for scenario in scenarios:
        calls, written = [], []
        after = copy.deepcopy(draft)
        if scenario == "source_only":
            after[0]["evidence"] = "Visible source label, different wording"
        elif scenario in {"changed", "invalid_merge", "truncated_repair"}:
            after[0]["value"], after[0]["evidence"] = "11", "Visible source value"

        class FakeEngine:
            def __init__(self, adapters=False):
                if adapters is not True:
                    raise ValueError("evaluation must initialize both adapters")

            def call(self, prompt, images, adapter, max_tokens, label, seed=core.SEED):
                call = dict(prompt=prompt, images=copy.deepcopy(images), adapter=adapter,
                            max_tokens=max_tokens, label=label, seed=seed)
                calls.append(call)
                if label.startswith("repair:"):
                    mode = label.rsplit(":", 1)[-1]
                    output = core.target_patch(draft, after) if mode == "patch" else {"records": after}
                    text = "not JSON" if scenario == "invalid_repair" else json.dumps(output)
                    finish = "length" if scenario == "truncated_repair" else "stop"
                elif label.startswith("merge:"):
                    text = "missing answer tags" if scenario == "invalid_merge" else "<answer>11</answer>"
                    finish = "stop"
                else:
                    raise ValueError("unexpected generation stage")
                return dict(text=text, finish_reason=finish, request_fingerprint=digest({
                    k: v for k, v in call.items() if k != "label"}))

        draft_row = dict(case_id=fixture["case_id"], records=draft,
                         method_input_sha256=digest(fixture["method_input"]),
                         parse_error="audit parse error" if scenario == "draft_error" else None)

        def fake_rows(file):
            return [draft_row] if Path(file).name == "drafts.jsonl" else []

        try:
            with patch.multiple(runtime, Engine=FakeEngine, verify_freeze=lambda: {},
                                rows=fake_rows, selected=lambda split: [fixture],
                                adapter_digest=lambda name: "audit_adapter_" + name,
                                append=lambda file, value: written.append((Path(file).name, copy.deepcopy(value)))), redirect_stdout(io.StringIO()):
                runtime.evaluate(SimpleNamespace(split="confirm"))
            results = [r for file, r in written if file == "results.jsonl"]
            expected_arms = {c + ":" + m for c in ("ordinary_data", "intervention_data") for m in ("patch", "rewrite")}
            if len(results) != 4 or {r["arm"] for r in results} != expected_arms:
                raise ValueError("evaluation did not preserve all four arms")
            repair_calls = [c for c in calls if c["label"].startswith("repair:")]
            merge_calls = [c for c in calls if c["label"].startswith("merge:")]
            expected_repair_count = 0 if scenario == "draft_error" else 4
            expected_merge_count = 4 if scenario in {"changed", "invalid_merge"} else 0
            if len(repair_calls) != expected_repair_count or len(merge_calls) != expected_merge_count:
                raise ValueError("unexpected repair/merge call count")
            for call in repair_calls:
                mode = call["label"].rsplit(":", 1)[-1]
                if call["prompt"] != runtime.build_repair_prompt(fixture, draft, mode):
                    raise ValueError("actual repair call prompt differs")
                if call["images"] != fixture["method_input"]["actual_qa_images"]:
                    raise ValueError("actual repair image order differs")
                if call["adapter"] not in {"ordinary_data", "intervention_data"} or call["max_tokens"] != 2048:
                    raise ValueError("repair adapter/token budget differs")
            for call in merge_calls:
                if call["adapter"] != "base" or call["images"] or call["max_tokens"] != 2048:
                    raise ValueError("merge must use the same fixed text-only base model")
                if call["prompt"] != core.merge_prompt(fixture["method_input"]["question"], after):
                    raise ValueError("merge call includes extra arm-specific information")
            for result in results:
                expected_answer = "11" if scenario == "changed" else fixture["method_input"]["predicted_answer"]
                if result["predicted_answer"] != expected_answer:
                    raise ValueError("common no-op/error fallback was not preserved")
            if sentinel in json.dumps(calls):
                raise ValueError("evaluation-only sentinel reached an actual call")
        except Exception as exc:
            execution_errors.append(f"{scenario}: {type(exc).__name__}: {exc}")
    audit.check("runtime_four_arm_mock_execution_boundaries", execution_errors,
                {"scenarios": list(scenarios), "real_model_calls": 0})
    extraction_errors = []
    for scenario in ("valid", "truncated", "over_eight"):
        written, calls = [], []
        records = copy.deepcopy(draft)
        if scenario == "over_eight":
            records = [dict(draft[0], id=f"r{i}") for i in range(9)]

        class FakeExtractor:
            def call(self, prompt, images, adapter, max_tokens, label):
                calls.append((prompt, images, adapter, max_tokens))
                return dict(text=json.dumps({"records": records}),
                            finish_reason="length" if scenario == "truncated" else "stop",
                            request_fingerprint="audit_extraction")

        try:
            with patch.multiple(runtime, Engine=FakeExtractor, verify_freeze=lambda: {},
                                rows=lambda file: [], selected=lambda split: [fixture],
                                append=lambda file, row: written.append(copy.deepcopy(row))), redirect_stdout(io.StringIO()):
                runtime.extract(SimpleNamespace(split="dev"))
            if len(written) != 1 or len(calls) != 1:
                raise ValueError("extract must make one common transcription call")
            if calls[0] != (runtime.build_extract_prompt(fixture), [], "base", 2048):
                raise ValueError("extract observed images/private data or changed budget")
            if scenario == "valid":
                if written[0]["records"] != draft or written[0]["parse_error"] is not None:
                    raise ValueError("valid transcription was changed")
            elif written[0]["records"] != [] or not written[0]["parse_error"]:
                raise ValueError("truncated/oversized draft was not rejected")
        except Exception as exc:
            extraction_errors.append(f"{scenario}: {type(exc).__name__}: {exc}")
    audit.check("runtime_common_extraction_limits", extraction_errors)
    cache_errors = []
    try:
        # Exercise the real cache fast path. A cache miss must fail before a
        # model can be touched because this object has no model/torch members.
        engine = object.__new__(runtime.Engine)
        engine.adapter_hashes = {}
        engine.freeze_sha256 = "audit_frozen_contract"
        prompt = core.merge_prompt(fixture["method_input"]["question"], draft)
        request = dict(model=str(core.MODEL), adapter="base", adapter_sha256=None,
                       freeze_sha256=engine.freeze_sha256,
                       generation_environment_sha256=(audit.sha(OUT / "generation_environment.json")
                           if (OUT / "generation_environment.json").is_file() else None),
                       prompt=prompt, images=[], max_tokens=2048, temperature=0,
                       seed=core.SEED, max_pixels=512 * 512, min_pixels=256 * 256,
                       native_thinking=False)
        fingerprint = digest(request)
        engine.cache = {fingerprint: dict(request_id=7, request_fingerprint=fingerprint,
                                          text="<answer>10</answer>", cache_reused=False)}
        cache_log = []
        with patch.object(runtime, "append", lambda file, row: cache_log.append((Path(file).name, row))):
            response = engine.call(prompt, [], "base", 2048, "merge:audit:first")
            repeated = engine.call(prompt, [], "base", 2048, "merge:audit:other_arm")
        if response != repeated or not response["cache_reused"] or len(cache_log) != 2:
            raise ValueError("identical merge requests did not reuse one response")
        if any(file != "generation_logical_calls.jsonl" or not row["reused"] for file, row in cache_log):
            raise ValueError("cache hit created a physical request")
    except Exception as exc:
        cache_errors.append(f"{type(exc).__name__}: {exc}")
    audit.check("runtime_same_merge_reuses_exact_response", cache_errors)
    audit.summary["runtime"] = {"path": str(resolve(path)), "sha256": audit.sha(path),
                                "scope": "Pure prompt replay and in-memory orchestration; no executed real-request certification."}


def audit_saved_generation(audit, cases):
    """Replay saved model outputs and bind every accepted result to its payload."""
    from src.t030 import runtime

    required = [OUT / name for name in ("drafts.jsonl", "results.jsonl", "generation_requests.jsonl",
                "generation_responses.jsonl", "generation_logical_calls.jsonl", "generation_environment.json",
                "synthetic_results.jsonl", "kernel_smoke.json")]
    required += [core.ART / "adapters" / condition / "adapter_model.safetensors"
                 for condition in runtime.CONDITIONS]
    missing = [str(p) for p in required if not p.is_file()]
    result_path = OUT / "results.jsonl"
    result_rows = audit.rows(result_path) if result_path.is_file() else []
    audit.summary["saved_generation"] = {
        "results_sha256": audit.sha(result_path) if result_path.is_file() else None,
        "result_count": len(result_rows), "expected_result_count": len(cases or []) * 4,
    }
    if missing or not cases:
        audit.pending("saved_generation_payload_provenance", missing or "Case inputs unavailable")
        return

    def indexed(rows, key):
        result = {}
        for row in rows:
            value = key(row)
            if value in result:
                raise ValueError("Duplicate saved identity: " + str(value))
            result[value] = row
        return result

    def need(condition, message):
        if not condition:
            raise ValueError(message)

    cases_by_id = {c["case_id"]: c for c in cases}
    drafts = indexed(audit.rows(OUT / "drafts.jsonl"), lambda r: r["case_id"])
    results = indexed(result_rows, lambda r: (r["case_id"], r["arm"]))
    journal = audit.rows(OUT / "generation_requests.jsonl")
    starts = indexed([r for r in journal if r["event"] == "start"], lambda r: r["request_id"])
    ends = indexed([r for r in journal if r["event"] == "end"], lambda r: r["request_id"])
    responses = indexed(audit.rows(OUT / "generation_responses.jsonl"), lambda r: r["request_fingerprint"])
    logical_rows = audit.rows(OUT / "generation_logical_calls.jsonl")
    logical = {(r["label"], r["request_fingerprint"], r["physical_request_id"])
               for r in logical_rows}
    expected_results = {(cid, condition + ":" + mode) for cid in cases_by_id
                        for condition in runtime.CONDITIONS for mode in runtime.MODES}
    unknown = (set(drafts) - set(cases_by_id)) | {cid for cid, arm in set(results) - expected_results}
    need(not unknown, "Unknown saved case/arm identities")
    if set(drafts) != set(cases_by_id) or set(results) != expected_results:
        audit.pending("saved_generation_payload_provenance", {
            "drafts": len(drafts), "expected_drafts": len(cases),
            "results": len(results), "expected_results": len(expected_results)})
        return
    environment_path = OUT / "generation_environment.json"
    environment = json.loads(environment_path.read_text())
    environment_sha = audit.sha(environment_path)
    freeze_sha = audit.sha(OUT / "freeze.json")
    overlay_manifest = core.ART / "fla_overlay_manifest.json"
    need(environment.get("overlay_manifest_sha256") == audit.sha(overlay_manifest), "Overlay manifest identity differs")
    overlay = json.loads(overlay_manifest.read_text())
    need(environment.get("overlay") == overlay["overlay_path"]
         and environment.get("module_path") == str(Path(overlay["overlay_path"]) / "fla/__init__.py"),
         "Inference imported FLA outside the isolated overlay")
    need(environment.get("script_sha256") == audit.sha(ROOT / "src/t030/kernel_smoke.py"),
         "Inference environment inspection source differs")
    need(environment.get("function_modules") == ["fla.ops.gated_delta_rule.chunk", "fla.ops.gated_delta_rule.fused_recurrent"],
         "Inference kernel function modules differ")
    need(all(environment.get("versions", {}).get(name) == "0.6.0"
             for name in ("fla-core", "flash-linear-attention")), "Inference overlay version differs")
    for file in overlay["files"]:
        need(audit.sha(Path(overlay["overlay_path"]) / file["path"]) == file["sha256"],
             "Installed overlay file differs: " + file["path"])
    need(environment.get("training_used_overlay") is False, "Training/inference kernel boundary differs")
    adapter_hashes = {condition: digest({p.name: audit.sha(p) for p in (core.ART / "adapters" / condition).glob("*") if p.is_file()})
                      for condition in runtime.CONDITIONS}
    errors = []
    formal_fps = set()
    physical_fps = set()
    for request_id, start in starts.items():
        if start["request_fingerprint"] in physical_fps:
            errors.append(f"Duplicate physical request fingerprint: {request_id}")
        physical_fps.add(start["request_fingerprint"])
        if request_id not in ends:
            errors.append(f"Unsettled physical generation request: {request_id}")
        elif ends[request_id].get("request_fingerprint") != start.get("request_fingerprint"):
            errors.append(f"Physical completion fingerprint differs: {request_id}")
        if digest(start["spec"]) != start["request_fingerprint"]:
            errors.append(f"Physical payload hash differs: {request_id}")
        response = responses.get(start["request_fingerprint"])
        if response is None or response.get("request_id") != request_id:
            errors.append(f"Physical request has no unique saved response: {request_id}")
    if set(ends) - set(starts):
        errors.append("Orphan physical generation completions")
    if set(responses) != physical_fps:
        errors.append("Orphan physical generation responses")
    for logical_row in logical_rows:
        response = responses.get(logical_row["request_fingerprint"])
        if response is None or response["request_id"] != logical_row["physical_request_id"]:
            errors.append("Logical generation call has no matching physical response")

    def request(fp, prompt, images, adapter, label, max_tokens=2048):
        response = responses[fp]
        start = starts[response["request_id"]]
        spec = start["spec"]
        end = ends[response["request_id"]]
        expected = dict(model=str(core.MODEL), adapter=adapter,
                        freeze_sha256=freeze_sha, generation_environment_sha256=environment_sha,
                        adapter_sha256=adapter_hashes.get(adapter), prompt=prompt,
                        images=[{k: im[k] for k in ("path", "sha256", "physical_page")} for im in images],
                        max_tokens=max_tokens, temperature=0, seed=core.SEED,
                        max_pixels=512 * 512, min_pixels=256 * 256, native_thinking=False)
        need(spec == expected and start["request_fingerprint"] == fp, "Model payload differs from exact public reconstruction")
        need(end.get("success") is True and end["request_fingerprint"] == fp, "Referenced physical request did not succeed")
        need((label, fp, response["request_id"]) in logical, "Missing logical-to-physical call binding")
        need(response["adapter"] == adapter and response["num_images"] == len(images), "Response adapter/image count differs")
        need(0 <= response["completion_tokens"] <= max_tokens, "Output token budget differs")
        need(0 < response["prompt_tokens"] <= 24576, "Input token budget differs")
        for image in images:
            need(audit.sha(image["path"]) == image["sha256"], "Actual model image bytes changed")
        formal_fps.add(fp)
        return response

    try:
        smoke = json.loads((OUT / "kernel_smoke.json").read_text())
        sample = audit.rows(OUT / "training/ordinary_val.jsonl")[0]
        image = dict(path=sample["image_path"], sha256=sample["metadata"]["image_sha256"], physical_page=1)
        response = request(smoke["response"]["request_fingerprint"], sample["prompt"] + "\n",
                           [image], "base", "smoke:fla_inference", max_tokens=256)
        need(smoke.get("passed") is True and smoke.get("environment_sha256") == environment_sha
             and response["text"].strip(), "Inference kernel smoke did not pass in the bound environment")
        need(smoke["response"] == response, "Kernel smoke raw response differs")
    except Exception as exc:
        errors.append(f"kernel_smoke: {exc}")

    for cid, case in cases_by_id.items():
        try:
            draft = drafts[cid]
            need(draft["method_input_sha256"] == case["method_input_sha256"], "Draft input identity differs")
            response = request(draft["request_fingerprint"], runtime.build_extract_prompt(case), [], "base", "extract:" + cid)
            error = None
            try:
                need(response["finish_reason"] != "length", "Draft output truncated")
                records = core.canonical(core.parse_json(response["text"])["records"])
                need(len(records) <= 8, "Draft exceeds eight-record capacity")
            except (ValueError, KeyError, TypeError) as exc:
                records, error = [], str(exc)
            need(draft["records"] == records and bool(draft["parse_error"]) == bool(error), "Draft does not replay from saved raw")
        except Exception as exc:
            errors.append(f"extract/{cid}: {exc}")

    for (cid, arm), result in results.items():
        try:
            case, draft = cases_by_id[cid], drafts[cid]
            public = runtime.public_case(case)
            condition, mode = arm.split(":")
            need(result["condition"] == condition and result["mode"] == mode, "Arm condition/mode differs")
            need(result["sample_id"] == case["sample_id"] and result["split"] == case["split"], "Result sample identity differs")
            need(result["method_input_sha256"] == digest(public) and result["draft_sha256"] == digest(draft["records"]), "Result public/draft binding differs")
            need(result["freeze_sha256"] == freeze_sha and result["adapter_sha256"] == adapter_hashes[condition], "Result freeze/adapter binding differs")
            fps = result["request_fingerprints"]
            after, repair_error, merge_error = core.canonical(draft["records"]), draft["parse_error"], None
            prediction = public["predicted_answer"]
            consumed = 0
            if not repair_error:
                response = request(fps[0], runtime.build_repair_prompt(case, draft["records"], mode),
                                   public["actual_qa_images"], condition, f"repair:{cid}:{arm}")
                consumed += 1
                try:
                    need(response["finish_reason"] != "length", "Repair output truncated")
                    after = core.apply_output(draft["records"], core.parse_json(response["text"]), mode, public["actual_qa_pages"])
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    repair_error = str(exc)
            semantic_changed = core.semantic_records(after) != core.semantic_records(draft["records"])
            if not repair_error and semantic_changed:
                response = request(fps[1], core.merge_prompt(public["question"], after), [], "base", f"merge:{cid}:{arm}")
                consumed += 1
                try:
                    need(response["finish_reason"] != "length", "Merge output truncated")
                    prediction = runtime.answer_text(response["text"])
                except ValueError as exc:
                    merge_error = str(exc)
            need(len(fps) == consumed, "Result has extra/missing repair or merge calls")
            need(result["records"] == after, "Applied records do not match saved repair raw")
            need(result["ledger_changed"] == (after != core.canonical(draft["records"])) and result["semantic_changed"] == semantic_changed,
                 "Changed/no-op decisions differ")
            need(bool(result["repair_parse_error"]) == bool(repair_error) and bool(result["merge_error"]) == bool(merge_error), "Format failure accounting differs")
            need(result["predicted_answer"] == prediction and result["original_preserved"] == (prediction == public["predicted_answer"]), "Final answer/fallback does not replay")
            need(result["execution_status"] == "success", "Unresolved result execution")
        except Exception as exc:
            errors.append(f"result/{cid}/{arm}: {exc}")

    validation = {r["id"]: r for r in audit.rows(OUT / "training/intervention_val.jsonl")}
    synthetic = indexed(audit.rows(OUT / "synthetic_results.jsonl"), lambda r: (r["condition"], r["id"]))
    expected_synthetic = {(c, sid) for c in runtime.CONDITIONS for sid in validation}
    if set(synthetic) != expected_synthetic:
        audit.pending("saved_generation_synthetic_completeness", {"available": len(synthetic), "expected": 96})
    for (condition, sid), result in synthetic.items():
        try:
            sample = validation[sid]
            need(result["source_id"] == sample["source_id"], "Synthetic source identity differs")
            image = dict(path=sample["image_path"], sha256=sample["metadata"]["image_sha256"], physical_page=1)
            response = request(result["request_fingerprint"], sample["prompt"], [image], condition, f"synthetic:{condition}:{sid}")
            recovered, error = False, None
            try:
                need(response["finish_reason"] != "length", "Synthetic output truncated")
                actual = core.apply_output(sample["metadata"]["draft"], core.parse_json(response["text"]), sample["metadata"]["output_mode"], [1])
                expected = core.canonical(sample["metadata"]["correct_records"])
                project = lambda records: [{k: v for k, v in r.items() if k != "evidence"} for r in records]
                recovered = project(actual) == project(expected)
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                error = str(exc)
            need(result["recovered"] == recovered and bool(result["parse_error"]) == bool(error), "Synthetic result does not replay")
        except Exception as exc:
            errors.append(f"synthetic/{condition}/{sid}: {exc}")
    if set(synthetic) == expected_synthetic:
        # No hidden or abandoned formal calls may be omitted from the budget.
        # The single earlier transport smoke is explicitly outside formal inference.
        for start in starts.values():
            if start["request_fingerprint"] not in formal_fps:
                if start["label"] != "smoke:synthetic_base":
                    errors.append("Unaccounted physical generation: " + start["label"])
        if sum(r["label"] == "smoke:synthetic_base" for r in starts.values()) > 1:
            errors.append("Multiple historical transport smoke requests")
    audit.check("saved_generation_payload_provenance", errors, {
        "drafts": len(drafts), "results": len(results), "synthetic": len(synthetic),
        "referenced_physical_responses": len(formal_fps), "generation_environment_sha256": environment_sha})
    audit.summary["saved_generation"].update(draft_count=len(drafts), synthetic_result_count=len(synthetic),
        generation_environment_sha256=environment_sha, adapter_hashes=adapter_hashes,
        request_journal_sha256=audit.sha(OUT / "generation_requests.jsonl"),
        response_journal_sha256=audit.sha(OUT / "generation_responses.jsonl"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="audit prepared artifacts without models or APIs")
    mode.add_argument("--execution", action="store_true", help="also replay complete saved generation artifacts")
    parser.add_argument("--cases", type=Path, default=OUT / "case_candidates.jsonl")
    parser.add_argument("--training", type=Path, default=OUT / "training")
    parser.add_argument("--freeze", type=Path, default=OUT / "freeze.json")
    parser.add_argument("--runtime", type=Path, default=ROOT / "src/t030/runtime.py")
    args = parser.parse_args()
    audit = Audit()
    cases = audit.section("cases_readable", lambda: audit_cases(audit, args.cases))
    audit.section("synthetic_readable", lambda: audit_synthetic(audit, args.training))
    audit.section("freeze_readable", lambda: audit_freeze(audit, args.freeze))
    audit.section("runtime_readable", lambda: audit_runtime_boundary(audit, args.runtime, cases))
    if args.execution:
        audit.section("saved_generation_readable", lambda: audit_saved_generation(audit, cases))
    result = audit.result()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return {"PASS": 0, "FAIL": 1, "PENDING": 2}[result["status"]]


if __name__ == "__main__":
    sys.exit(main())
