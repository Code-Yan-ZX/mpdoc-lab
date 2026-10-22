"""Read-only fixed T021-v2 discordance packets; no generation or judge clients.

Only T025 setup files and ART/T025 copies are written. Original traces, wire
bytes, summaries, PDFs, labels and parser outputs are never changed or rerun.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter, defaultdict
import copy
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import socket
import subprocess
from unittest.mock import patch

from src.t023.historical_context import verify_score

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T025"
ART = Path("/home/yzx/doct/artifacts/T025")
HISTORY = ROOT / "research/results/T021"
METHODS = ("sd", "sdp")
SUMMARY_DIRS = {"sd": Path("/home/yzx/doct/artifacts/SimpleDoc/outputs/qwen35_9b/summaries"),
                "sdp": Path("/home/yzx/doct/artifacts/mmlb/qwen35_9b/summaries")}
ANOMALOUS = {"mi_phone.pdf", "dr-vorapptchapter1emissionsources-121120210508-phpapp02_95.pdf"}


def rows(path):
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(value, ensure_ascii=False, indent=2) + "\n"
    if path.exists() and path.read_text() != body:
        raise ValueError("Refusing to replace an existing different setup artifact: " + str(path))
    if not path.exists():
        path.write_text(body)


def indexed(records, label):
    result = {}
    for row in records:
        key = row["sample_id"]
        if key in result:
            raise ValueError("Duplicate identity in " + label + ": " + key)
        result[key] = row
    return result


def protected_files():
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    prefixes = tuple(f"{directory}/T{number}/" for directory in ("research/results", "src")
                     for number in ("021", "022", "023", "024"))
    prefixes += ("src/t021/", "src/t021_revision/", "src/t022/", "src/t023/", "src/t024/",
                 "evaluation/", "agent/", "modules/", "pipeline/", "prompts/", "preprocess/", "utils/")
    result = []
    for name in sorted(filter(None, tracked)):
        path = Path(name)
        specific_document = (path.parent.as_posix() in ("research/reports", "research/protocols")
                             and re.match(r"T02[1-4](?:_|\.)", path.name))
        if name.startswith(prefixes) or specific_document:
            absolute = ROOT / name
            result.append(dict(path=name, sha256=sha(absolute), bytes=absolute.stat().st_size))
    return result


def verify_protected(snapshot):
    for item in snapshot:
        if sha(ROOT / item["path"]) != item["sha256"]:
            raise ValueError("Protected old asset changed: " + item["path"])


def load_history():
    cohort = indexed(rows(HISTORY / "cohort.jsonl"), "full cohort")
    if len(cohort) != 1091:
        raise ValueError("The fixed 1091-case identity cohort is required")
    results, scores = {}, {}
    for method in METHODS:
        results[method] = indexed(rows(HISTORY / f"revision_v2/formal/{method}/results.jsonl"), method + " results")
        scores[method] = indexed(rows(HISTORY / f"revision_v2/formal/{method}/scores.jsonl"), method + " scores")
        if results[method].keys() != cohort.keys() or scores[method].keys() != cohort.keys():
            raise ValueError("Full historical identity mismatch: " + method)
        for sid, case in cohort.items():
            if digest(case["input"]) != case["input_sha256"]:
                raise ValueError("Original case input hash mismatch: " + sid)
            verify_score(results[method][sid], scores[method][sid], case, method)
    return cohort, results, scores


def initialize():
    OUT.mkdir(parents=True, exist_ok=True)
    cohort, results, scores = load_history()
    selected = []
    for case in sorted(cohort.values(), key=lambda value: value["dataset_index"]):
        sid = case["sample_id"]
        sd, sdp = [scores[method][sid]["score"] for method in METHODS]
        if sd == sdp:
            continue
        selected.append({**case, "case_index": len(selected), "direction": "sdp_win" if sdp > sd else "sdp_loss",
                         "baseline_scores": {method: scores[method][sid]["score"] for method in METHODS},
                         "results_by_method": {method: results[method][sid] for method in METHODS},
                         "scores_by_method": {method: scores[method][sid] for method in METHODS},
                         "known_pdf_identity_anomaly": case["input"]["doc_id"] in ANOMALOUS})
    if len(selected) != 224 or Counter(case["direction"] for case in selected) != {"sdp_win": 130, "sdp_loss": 94}:
        raise ValueError("The fixed 130-win/94-loss population differs")
    snapshot = protected_files()
    save(OUT / "baseline_snapshot.json", snapshot)
    body = "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in selected)
    destination = OUT / "cohort.jsonl"
    if destination.exists() and destination.read_text() != body:
        raise ValueError("Existing T025 cohort differs")
    if not destination.exists():
        destination.write_text(body)
    inputs = [HISTORY / "cohort.jsonl", ROOT / "evaluation/evaluate_responses.py",
              ROOT / "src/t023/historical_context.py", Path(__file__),
              ROOT / "research/protocols/T025_discordant_trace_attribution.md",
              ROOT / "research/results/T022/provenance/pdf_resource_audit.json",
              ROOT / "research/results/T022/provenance/freeze_verification.json",
              ROOT / "data/MMLongBench/query_top_pages/top_pages_k30_full.json"]
    for method in METHODS:
        inputs += [HISTORY / f"revision_v2/formal/{method}/{name}" for name in ("results.jsonl", "scores.jsonl")]
        inputs += [HISTORY / f"formal/{method}/requests.jsonl"]
    save(OUT / "input_manifest.json", dict(
        schema_version="T025_fixed_discordance_setup_v1", full_case_count=1091, case_count=224,
        directions={"sdp_win": 130, "sdp_loss": 94}, case_order="dataset_index ascending; case_index 0..223",
        original_labels_unchanged=True, new_generation_requests=0, new_judge_requests=0, gpu_calls=0,
        cohort_sha256=sha(destination), baseline_snapshot_sha256=sha(OUT / "baseline_snapshot.json"),
        sources_and_inputs={str(path.resolve()): sha(path) for path in inputs},
        shared_overviews_excluded=["README.md", "research/STATUS.md", "research/USER_DIRECTIVES.md",
                                   "research/reports/EXPERIMENT_REVIEW.md"],
        original_population=dict(sd_correct=sum(scores["sd"][sid]["score"] for sid in cohort),
                                 sdp_correct=sum(scores["sdp"][sid]["score"] for sid in cohort),
                                 discordant=224, concordant=867),
        packet_root=str(ART / "packets"), image_root=str(ART / "qa_images"), pdf_text_root=str(ART / "pdf_text")))
    print(json.dumps(dict(initialized=True, cases=224, protected_files=len(snapshot),
                          first_ids=[case["sample_id"] for case in selected[:2]])), flush=True)


class Packets:
    def __init__(self):
        self.cases = rows(OUT / "cohort.jsonl")
        self.manifest = json.loads((OUT / "input_manifest.json").read_text())
        if sha(OUT / "cohort.jsonl") != self.manifest["cohort_sha256"]:
            raise ValueError("Prepared cohort changed")
        for path, expected in self.manifest["sources_and_inputs"].items():
            if sha(path) != expected:
                raise ValueError("Prepared input/source changed: " + path)
        self.snapshot = json.loads((OUT / "baseline_snapshot.json").read_text())
        verify_protected(self.snapshot)
        self.starts, self.ends = {}, {}
        self.summary_cache, self.pdf_cache, self.written_images = {}, {}, set()
        self.counts = Counter()
        self.pdf_audit = json.loads((ROOT / "research/results/T022/provenance/pdf_resource_audit.json").read_text())
        self.pdf_audit = {row["file"]: row for row in self.pdf_audit["files"]}
        self.assets_audit = json.loads((ROOT / "research/results/T022/provenance/freeze_verification.json").read_text())["static_assets"]
        for method in METHODS:
            starts, ends = {}, {}
            for event in rows(HISTORY / f"formal/{method}/requests.jsonl"):
                target = starts if event["event"] == "start" else ends
                if event["request_id"] in target:
                    raise ValueError("Duplicate original physical ledger event")
                target[event["request_id"]] = event
            if starts.keys() != ends.keys():
                raise ValueError("Original physical request lacks a terminal ledger event")
            self.starts[method], self.ends[method] = starts, ends
        self.references = self.load_references()

    def load_references(self):
        references = defaultdict(list)
        filename = ROOT / "research/results/T022/diagnostic/reviewed72.jsonl"
        for row in rows(filename):
            references[row["sample_id"]].append(dict(source="T022", path=str(filename), sha256=sha(filename), record=row))
        for task in ("T023", "T024"):
            old_cases = indexed(rows(ROOT / f"research/results/{task}/cohort.jsonl"), task + " cohort")
            for suffix in ("a", "b"):
                filename = ROOT / f"research/results/{task}/mechanism_review_{suffix}.json"
                if filename.exists():
                    data = json.loads(filename.read_text())
                    for row in data.get("cases", []):
                        sid = row["sample_id"]
                        references[sid].append(dict(source=task, path=str(filename), sha256=sha(filename), record=row,
                                                    old_input=old_cases.get(sid, {}).get("input")))
        return references

    def pdf(self, document):
        if document in self.pdf_cache:
            return self.pdf_cache[document]
        import fitz
        filename = ROOT / "data/MMLongBench/documents" / document
        content_hash = sha(filename)
        with fitz.open(filename) as pdf:
            pages = [dict(page=index+1, text=page.get_text()) for index, page in enumerate(pdf)]
        destination = ART / "pdf_text" / (content_hash + ".json")
        save(destination, dict(pdf_sha256=content_hash, pages=pages, page_count=len(pages),
                               extraction="PyMuPDF get_text(); complete physical pages, not a replacement for visuals"))
        original = self.pdf_audit.get(document)
        result = dict(path=str(filename), sha256=content_hash, page_count=len(pages),
                      full_text_path=str(destination), full_text_sha256=sha(destination),
                      T022_pdf_identity_record=original,
                      matches_T022_pdf_bytes=bool(original and original["sha256"] == content_hash),
                      known_identity_anomaly=document in ANOMALOUS,
                      note="Known anomalies remain in the 224-case population; do not infer a reader error from mismatched source identity.")
        self.pdf_cache[document] = result
        return result

    def summary(self, method, document, wanted):
        filename = SUMMARY_DIRS[method] / (document + ".json")
        key = str(filename)
        if key not in self.summary_cache:
            inventory = self.assets_audit["sd_summaries" if method == "sd" else "sdp_docmemo_page_summaries"]["files"]
            expected = inventory[filename.name]["sha256"]
            if sha(filename) != expected:
                raise ValueError("Original summary resource changed: " + key)
            self.summary_cache[key] = (json.loads(filename.read_text()), expected)
        data, expected = self.summary_cache[key]
        return dict(path=key, sha256=expected, pages={str(page): data["pages"][str(page)] for page in sorted(wanted)
                                                    if str(page) in data["pages"]},
                    missing_pages=[page for page in sorted(wanted) if str(page) not in data["pages"]],
                    note="Exact original page objects/strings, including blank summaries; requested union includes actual candidates, QA pages, and annotated locator pages.")

    def readable_payload(self, value, image_refs):
        if isinstance(value, list):
            return [self.readable_payload(item, image_refs) for item in value]
        if not isinstance(value, dict):
            return value
        output = {}
        for key, item in value.items():
            if key == "image_url" and isinstance(item, dict) and str(item.get("url", "")).startswith("data:"):
                url = item["url"]
                image_bytes = base64.b64decode(url.split(",", 1)[1], validate=True)
                image_hash = hashlib.sha256(image_bytes).hexdigest()
                destination = ART / "qa_images" / (image_hash + ".png")
                if image_hash not in self.written_images:
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    if destination.exists():
                        if sha(destination) != image_hash:
                            raise ValueError("Existing copied original image hash mismatch")
                    else:
                        with destination.open("xb") as handle:
                            handle.write(image_bytes)
                    self.written_images.add(image_hash)
                image_refs.append(dict(sha256=image_hash, bytes=len(image_bytes), path=str(destination)))
                output[key] = {**item, "url": "sha256:" + image_hash,
                               "readable_copy_original_image_path": str(destination)}
            else:
                output[key] = self.readable_payload(item, image_refs)
        return output

    def wire(self, record, kind):
        filename = Path(record[kind + "_path"])
        body = gzip.decompress(filename.read_bytes())
        if hashlib.sha256(body).hexdigest() != record[kind + "_sha256"]:
            raise ValueError("Original wire body hash mismatch: " + str(filename))
        self.counts[kind + "_wires_verified"] += 1
        binding = dict(path=str(filename), sha256=record[kind + "_sha256"], stored_sha256=sha(filename),
                       bytes=len(body), stored_bytes=filename.stat().st_size)
        try:
            return json.loads(body), binding
        except ValueError:
            return dict(non_json_response_text=body.decode("utf-8", errors="replace")), binding

    def method(self, case, method):
        result, score = case["results_by_method"][method], case["scores_by_method"][method]
        sid = case["sample_id"]
        trace_path = Path(result["trace_path"])
        if sha(trace_path) != result["trace_sha256"]:
            raise ValueError("Original trace hash mismatch: " + str(trace_path))
        trace = json.loads(trace_path.read_text())
        if "sample_id" in trace and (trace["sample_id"] != sid or trace["method"] != method
                                      or trace["input"] != {key: case["input"][key] for key in ("doc_id", "question")}):
            raise ValueError("Original trace identity mismatch")
        self.counts["traces_verified"] += 1
        starts = sorted((row for row in self.starts[method].values() if row["sample_id"] == sid),
                        key=lambda row: row["started_unix"])
        if [row["request_id"] for row in starts] != result["request_ids"]:
            raise ValueError("Original result does not cover all sample physical requests")
        http_requests, by_stage = [], defaultdict(list)
        for start in starts:
            end = self.ends[method][start["request_id"]]
            if start["method"] != method or end["sample_id"] != sid:
                raise ValueError("Original physical ledger identity differs")
            payload, request_binding = self.wire(start, "request")
            stage = "qa" if any(isinstance(message.get("content"), list) for message in payload["messages"]) else "retrieval"
            images = []
            readable = self.readable_payload(payload, images)
            if [image["sha256"] for image in images] != [image["sha256"] for image in start["images"]]:
                raise ValueError("Original actual wire image hashes differ from original ledger")
            response, response_binding = None, None
            if end.get("response_path"):
                response, response_binding = self.wire(end, "response")
                if "choices" in response:
                    choices = [{key: choice.get(key) for key in ("index", "finish_reason", "message")}
                               for choice in response["choices"]]
                    if choices != end.get("choices", []) or response.get("usage") != end.get("usage"):
                        raise ValueError("Original response bytes differ from ledger choices/usage")
            elif not end.get("error"):
                raise ValueError("Physical request has neither response bytes nor a recorded transport error")
            item = dict(request_index=len(http_requests), request_id=start["request_id"], stage=stage,
                        stage_physical_attempt_index=len(by_stage[stage]), ledger_start=start, ledger_end=end,
                        wire=dict(request=request_binding, response=response_binding), request_payload=readable,
                        response_payload=response, original_image_refs=images)
            http_requests.append(item)
            by_stage[stage].append(item)
        events = [{"event_index": index, **event} for index, event in enumerate(trace.get("trace", []))]
        attempts, last_images = [], None
        for event in events:
            if event["event"] == "qa_images":
                last_images = event
            if event["event"] in ("candidates", "qa_input"):
                stage = "retrieval" if event["event"] == "candidates" else "qa"
                attempts.append(dict(attempt_index=len(attempts), stage=stage, input_event=event,
                                     image_event=last_images if stage == "qa" else None, raw_events=[]))
            elif event["event"] in ("retrieval_raw", "qa_raw"):
                stage = "retrieval" if event["event"] == "retrieval_raw" else "qa"
                if not attempts or attempts[-1]["stage"] != stage:
                    raise ValueError("Original trace attempt/raw sequence is ambiguous")
                attempts[-1]["raw_events"].append(event)
        physical = iter(http_requests)
        for attempt in attempts:
            request = next(physical, None)
            if not request or request["stage"] != attempt["stage"]:
                raise ValueError("Trace/physical stage sequence differs: " + method + ":" + sid)
            attempt["request_id"] = request["request_id"]
            attempt["actual_request_messages"] = request["request_payload"]["messages"]
            for event in attempt["raw_events"]:
                observed = event.get("raw_content")
                choices = request["ledger_end"].get("choices", [])
                if isinstance(observed, str) and not any(choice.get("message", {}).get("content") == observed for choice in choices):
                    raise ValueError("Original raw event is not bound to physical completion")
            if attempt["stage"] == "qa":
                content = request["request_payload"]["messages"][0]["content"]
                text = "\n".join(part.get("text", "") for part in content if part.get("type") == "text")
                summary = re.search(r"<document_summary>\s*(.*?)\s*</document_summary>", text, re.S)
                attempt["document_summary_actually_used_for_qa"] = summary.group(1) if summary else None
                attempt["actual_image_refs"] = request["original_image_refs"]
                image_event = attempt["image_event"]
                if image_event and ([image["sha256"] for image in request["original_image_refs"]] != image_event["image_sha256"]
                                    or attempt["input_event"]["pages_for_qa"] != image_event["pages_for_qa"]):
                    raise ValueError("Original QA physical images/page labels mismatch")
        if next(physical, None) is not None:
            raise ValueError("An original physical request has no traced logical attempt")
        qa_indices = [attempt["input_event"]["event_index"] for attempt in attempts if attempt["stage"] == "qa"]
        for attempt in attempts:
            attempt["unused_retrieval_after_last_qa"] = bool(attempt["stage"] == "retrieval" and qa_indices
                                                            and attempt["input_event"]["event_index"] > max(qa_indices))
        config = trace.get("config", {})
        if config and Path(config["summaries_dir"]) != SUMMARY_DIRS[method]:
            raise ValueError("Unexpected original summary resource source")
        return dict(result_v2=result, score_v2=score, trace_path=str(trace_path), trace_sha256=result["trace_sha256"],
                    trace=trace, events=events, attempts=attempts, http_requests=http_requests,
                    recorded_v2_terminal=dict(predicted_answer=result["predicted_answer"], execution_status=result["execution_status"],
                                              final_extraction=result["final_extraction"], finish_reason=result.get("final_finish_reason")),
                    note="Trace.document_summary may describe an inert final retrieval; actual QA summaries/messages are stored per QA attempt above.")

    def packet(self, case):
        sides = {method: self.method(case, method) for method in METHODS}
        wanted = set(case["input"].get("evidence_pages", []))
        for side in sides.values():
            for event in side["events"]:
                wanted.update(event.get("candidates", []))
                wanted.update(event.get("pages_for_qa", []))
        summaries = {method: self.summary(method, case["input"]["doc_id"], wanted) for method in METHODS}
        for method in METHODS:
            sides[method]["summary_resource"] = summaries[method]
        pdf = self.pdf(case["input"]["doc_id"])
        references = []
        for reference in self.references.get(case["sample_id"], []):
            reference = copy.deepcopy(reference)
            if reference["source"] == "T022":
                record = reference["record"]
                matches = (record.get("doc_id") == case["input"]["doc_id"]
                           and record.get("question") == case["input"]["question"]
                           and record.get("trace_sha256") == sides["sdp"]["trace_sha256"]
                           and record.get("pdf_sha256") == pdf["sha256"])
                reference["same_case_trace_and_pdf"] = matches
                reference["allowed_use"] = "existing factual locator after checking both current historical traces" if matches else "unverified locator only; trace or identity mismatch"
            else:
                reference["same_input_identity"] = reference.pop("old_input", None) == case["input"]
                reference["same_historical_trace"] = False
                reference["allowed_use"] = "PDF fact-location reference only; T023/T024 generated navigation/QA paths differ and must not be reused as T021 evidence"
            references.append(reference)
        destination = ART / "packets" / (case["sample_id"] + ".json")
        save(destination, dict(schema_version="T025_original_trace_packet_v1", case=case, pdf=pdf, methods=sides,
                               summary_files_by_source=summaries, existing_fact_references=references,
                               new_generation_requests=0, new_judge_requests=0, gpu_calls=0,
                               notes=["Readable request copies replace image data URLs with SHA256 and local copies of the exact original bytes; compressed original wire bytes remain read-only and fully hash-verified.",
                                      "Every candidate/retrieval/QA attempt is retained in original event order, including unused trailing retrieval.",
                                      "Annotated evidence pages are locators, not proof that a necessary fact was exposed or missing."]))
        self.counts["packets_written"] += 1
        return dict(case_index=case["case_index"], sample_id=case["sample_id"], dataset_index=case["dataset_index"],
                    direction=case["direction"], path=str(destination), sha256=sha(destination), bytes=destination.stat().st_size,
                    pdf_sha256=pdf["sha256"], pdf_text_path=pdf["full_text_path"],
                    trace_sha256={method: sides[method]["trace_sha256"] for method in METHODS},
                    original_physical_requests=sum(len(side["http_requests"]) for side in sides.values()))

    def run(self, limit, phase):
        planned = self.cases[:limit] if limit else self.cases
        index_path = OUT / "packet_index.jsonl"
        old = indexed(rows(index_path), "packet index")
        for case in planned:
            sid = case["sample_id"]
            if sid in old:
                if sha(old[sid]["path"]) != old[sid]["sha256"]:
                    raise ValueError("Existing packet changed: " + sid)
                continue
            record = self.packet(case)
            with index_path.open("a") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                import os
                os.fsync(handle.fileno())
            old[sid] = record
            print(json.dumps(dict(sample_id=sid, case_index=case["case_index"], completed=len(old), **dict(self.counts))), flush=True)
        verify_protected(self.snapshot)
        save(OUT / ("smoke_setup.json" if phase == "smoke" else "packet_setup_completion.json"), dict(
            phase=phase, planned_cases=len(planned), completed_packets=len(old), new_work_counts=dict(self.counts),
            cumulative_traces_verified=2*len(old), complete=len(old) == 224,
            protected_files_unchanged=len(self.snapshot), prepare_source_sha256=sha(__file__),
            cohort_sha256=sha(OUT / "cohort.jsonl"), packet_index_sha256=sha(index_path),
            new_generation_requests=0, new_judge_requests=0, gpu_calls=0, network_attempts=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("initialize", "packets"))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--phase", choices=("smoke", "full"), default="full")
    args = parser.parse_args()
    attempts = []
    def deny_network(*unused_args, **unused_kwargs):
        attempts.append(True)
        raise RuntimeError("T025 is offline; network connections are prohibited")
    with patch.object(socket, "create_connection", deny_network), patch.object(socket.socket, "connect", deny_network):
        initialize() if args.command == "initialize" else Packets().run(args.limit, args.phase)
    if attempts:
        raise RuntimeError("Unexpected attempted network connection")


if __name__ == "__main__":
    main()
