"""Offline independent T023 identity, only-summary, wire and judge audit.

No model client is constructed and no transport interceptor is installed. Empty
or incomplete pilot artifacts are reported as pending; --allow-partial permits
preflight/smoke use but never suppresses a failed assertion.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import contextlib
import copy
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "research/results/T023"
ARMS = ("local", "official")


def sha(body):
    return hashlib.sha256(body).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()


def canonical(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=False,
                          separators=(",", ":")).encode())


def path(value):
    value = Path(value)
    return value if value.is_absolute() else ROOT / value


def read(value):
    return json.loads(path(value).read_text())


def rows(value):
    value = path(value)
    return [json.loads(line) for line in value.read_text().splitlines() if line.strip()] if value.exists() else []


def as_object(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: as_object(item) for key, item in value.items()})
    return [as_object(item) for item in value] if isinstance(value, list) else value


class Audit:
    def __init__(self, output, render_pairs, allow_partial=False):
        self.output = output
        self.render_pairs = render_pairs
        self.allow_partial = allow_partial
        self.errors, self.pending = [], []
        self.counts = Counter()
        self.normalized, self.results, self.traces = {}, {}, {}
        self.rendered = {}

    def check(self, condition, label):
        self.counts["assertions"] += 1
        if not condition:
            self.errors.append(label)
        return bool(condition)

    def binding(self, filename, expected, label):
        filename = path(filename)
        return self.check(filename.exists() and sha(filename.read_bytes()) == expected, label)

    def settled(self, condition, label):
        """A live request is pending during a partial snapshot, never a retry."""
        if not condition and self.allow_partial:
            self.pending.append(label)
            return False
        return self.check(condition, label)

    def assets(self):
        self.plan = read(self.output / "plan.json")
        self.plan_hash = sha((self.output / "plan.json").read_bytes())
        cohort = rows(self.output / "cohort.jsonl")
        self.cases = {row["sample_id"]: row for row in cohort}
        self.check(len(cohort) == len(self.cases) == 80, "exact 80 unique planned cases")
        self.check(self.plan["cases"] == cohort, "plan/cohort ordered equality")
        self.check(len({r["input"]["doc_id"] for r in cohort}) == 80, "80 distinct documents")
        self.check(Counter(r["group"] for r in cohort) == {"single": 35, "multi": 25, "NA": 20}, "metadata quotas")
        excluded = set(self.plan["selection"]["excluded_pdf_identity_anomalies"])
        self.check(not excluded & {r["input"]["doc_id"] for r in cohort}, "identity anomalies excluded")
        self.check(self.plan["cohort_sha256"] == sha((self.output / "cohort.jsonl").read_bytes()), "plan cohort hash")
        config = self.plan["config"]
        for key, value in {"model": "docmemo-model", "max_iter": 2, "max_rounds": 2,
                           "max_tokens": 16384, "max_pages": 9, "max_call_retries": 3,
                           "max_page_retrieval": 30, "native_thinking": False,
                           "seed_base": 20261022, "dpi": 150}.items():
            self.check(config.get(key) == value, "fixed config " + key)
        self.check(config["judge"] == {"model": "gpt-6-luna", "max_tokens": 512,
                                      "temperature": 0, "add_notanswerable": True}, "standing judge settings")
        snapshot = read(self.output / "baseline_snapshot.json")
        self.check(len(snapshot) == 18, "all 18 historical baseline bindings retained")
        for item in snapshot:
            self.binding(item["path"], item["sha256"], "historical baseline unchanged: " + item["path"])
        frozen = self.output / "freeze.json"
        if frozen.exists():
            freeze = read(frozen)
            self.check(freeze["plan_sha256"] == self.plan_hash, "freeze plan hash")
            self.binding(self.output / "cohort.jsonl", freeze["cohort_sha256"], "freeze cohort hash")
            self.binding(self.output / "baseline_snapshot.json", freeze["baseline_snapshot_sha256"], "freeze baseline manifest")
            self.binding(self.output / "prefix_check.json", freeze["prefix_check_sha256"], "freeze prefix proof")
            for filename, expected in freeze["sources"].items():
                self.binding(filename, expected, "frozen source: " + filename)
            self.check(freeze["resources"] == read(self.output / "resource_manifest.json"), "freeze resource manifest equality")
        else:
            self.pending.append("freeze.json absent")
        for filename, expected in read(self.output / "resource_manifest.json").items():
            self.binding(filename, expected, "frozen resource: " + filename)
        self.binding(ROOT / "evaluation/evaluate_responses.py", config["evaluator_sha256"], "unchanged standing evaluator")
        cache = read(config["candidate_cache_path"])
        cache = cache.get("entries", cache)
        for sid, case in self.cases.items():
            public = case["input"]
            key = hashlib.sha1(f"{public['doc_id']}\n{public['question']}".encode()).hexdigest()
            entry = cache[key]
            expected = entry.get("top_pages", []) if isinstance(entry, dict) else entry
            self.check(case["candidate_pages"] == [int(p) for p in expected[:30]], sid + ": original candidate cache")
        self.counts["baseline_files"] = len(snapshot)
        self.counts["resource_files"] = len(read(self.output / "resource_manifest.json"))

    def wire(self, record, kind):
        filename = path(record[kind + "_path"])
        if not self.check(filename.exists(), "wire exists: " + str(filename)):
            return None
        body = gzip.decompress(filename.read_bytes())
        self.check(sha(body) == record[kind + "_sha256"], "uncompressed wire hash: " + str(filename))
        self.check(sha(filename.read_bytes()) == record[kind + "_stored_sha256"], "stored wire hash: " + str(filename))
        return json.loads(body)

    def expected_selection(self, arm, case):
        config, public = self.plan["config"], case["input"]
        summary = read(path(config["summary_dirs"][arm]) / (public["doc_id"] + ".json"))["pages"]
        # This is the original numeric-page formatter, including empty-summary
        # skipping. Blank strings and XML-like strings remain unmodified.
        supplied = {str(p): summary[str(p)] for p in case["candidate_pages"]}
        formatted = "".join(f"Page {page}: {item['summary']}\n\n"
                            for page, item in sorted(supplied.items(), key=lambda pair: int(pair[0]))
                            if "summary" in item and item["summary"])
        template = (ROOT / "prompts/page_retrieval_prompt.txt").read_text()
        return (template.format(PAGE_SUMMARIES=formatted, USER_QUERY=public["question"]),
                template.format(PAGE_SUMMARIES="{PAGE_SUMMARIES}", USER_QUERY=public["question"]))

    def qa_prompt(self, case, trace, image_event, qa_event):
        selected = image_event["requested_pages"]
        texts = [""] * len(selected)
        text_path = ROOT / "data/MMLongBench/text_doc" / case["input"]["doc_id"].replace(".pdf", ".txt")
        try:
            data = json.loads(text_path.read_bytes())
            texts = [str(data[int(page) - 1]) for page in selected]
        except Exception:
            pass
        pages = qa_event["pages_for_qa"]
        aligned = [texts[selected.index(page)] for page in pages]
        text = "\n\n".join(f"--- Page {page} Text ---\n{value}"
                           for page, value in zip(pages, aligned) if value.strip())
        retrieval = trace.get("retriever_messages", [])
        document_summary = json.loads(retrieval[0]["content"]).get("document_summary", "") if retrieval else ""
        return (ROOT / "prompts/doc_qa_prompt.txt").read_text().format(
            QUESTION=case["input"]["question"], DOCUMENT_SUMMARY=document_summary.strip(),
            RETRIEVED_PAGE_NUMBERS=", ".join(map(str, pages)), PAGE_TEXT=text)

    def check_images(self, arm, sid, payload, start, trace, qa_index):
        key = f"{arm}:{sid}"
        events = trace.get("trace", [])
        qa = [event for event in events if event["event"] == "qa_input"]
        images = [event for event in events if event["event"] == "qa_images"]
        if not self.check(qa_index < len(qa) and len(images) == 1, key + ": QA event binding"):
            return
        event, rendered = qa[qa_index], images[0]
        pages = event["pages_for_qa"]
        self.check(event["question_used"] == self.cases[sid]["input"]["question"], key + ": QA original question")
        self.check(pages == event["image_physical_pages"] == rendered["pages_for_qa"] == rendered["image_physical_pages"], key + ": physical image/label order")
        self.check(len(pages) <= 9 and len(set(pages)) == len(pages), key + ": valid unique nine-page cap")
        self.check(rendered["image_dpi"] == 150, key + ": render DPI")
        content = payload["messages"][0]["content"]
        expected_prompt = self.qa_prompt(self.cases[sid], trace, rendered, event)
        self.check(content[0] == {"type": "text", "text": expected_prompt}, key + ": exact QA text/page-label/document-summary prompt")
        actual = [sha(base64.b64decode(part["image_url"]["url"].split(",", 1)[1]))
                  for part in content if part.get("type") == "image_url"]
        self.check(actual == rendered["image_sha256"] == [item["sha256"] for item in start["images"]], key + ": actual wire image hashes/order")
        self.check(len(actual) == len(pages) == start["image_count"], key + ": image exposure counts")
        if sid in list(self.cases)[:self.render_pairs]:
            import fitz

            pdf_path = ROOT / "data/MMLongBench/documents" / self.cases[sid]["input"]["doc_id"]
            with fitz.open(pdf_path) as pdf:
                for page, expected in zip(pages, actual):
                    cache_key = (str(pdf_path), page)
                    if cache_key not in self.rendered:
                        self.rendered[cache_key] = sha(pdf[page - 1].get_pixmap(dpi=150).tobytes("png"))
                    self.check(self.rendered[cache_key] == expected, key + f": physical PDF re-render page {page}")
                    self.counts["physical_page_comparisons"] += 1

    def arm(self, arm):
        arm_out = self.output / "arms" / arm
        terminal = rows(arm_out / "results.jsonl")
        by_sid = {row["sample_id"]: row for row in terminal}
        self.check(len(by_sid) == len(terminal), arm + ": unique terminal results")
        self.check(set(by_sid) <= self.cases.keys(), arm + ": only planned cases")
        missing = sorted(self.cases.keys() - by_sid.keys())
        if missing:
            self.pending.append({"arm": arm, "missing_results": missing})
        sample_events = rows(arm_out / "samples.jsonl")
        sample_starts = [r["sample_id"] for r in sample_events if r["event"] == "start"]
        sample_ends = [r["sample_id"] for r in sample_events if r["event"] == "end"]
        self.check(len(set(sample_starts)) == len(sample_starts) and len(set(sample_ends)) == len(sample_ends), arm + ": unique sample starts/ends")
        self.check(set(sample_ends) <= set(sample_starts), arm + ": every sample end has a start")
        self.settled(set(sample_starts) == set(sample_ends) == set(by_sid), arm + ": live or unsettled sample ledger")
        ledger = rows(arm_out / "requests.jsonl")
        starts = {r["request_id"]: r for r in ledger if r["event"] == "start"}
        ends = {r["request_id"]: r for r in ledger if r["event"] == "end"}
        self.check(len(starts) == sum(r["event"] == "start" for r in ledger), arm + ": unique request starts")
        self.check(len(ends) == sum(r["event"] == "end" for r in ledger), arm + ": unique request ends")
        self.check(ends.keys() <= starts.keys(), arm + ": every request end has a start")
        self.settled(starts.keys() == ends.keys(), arm + ": live or unsettled physical requests")
        self.check(len(starts) <= 480, arm + ": arm physical request budget")
        self.counts["generation_requests"] += len(starts)
        for sid, result in by_sid.items():
            key = f"{arm}:{sid}"
            case = self.cases[sid]
            self.results[sid, arm] = result
            self.check(result["arm"] == arm and result["plan_sha256"] == self.plan_hash, key + ": arm/plan identity")
            self.check(result["input"] == case["input"], key + ": full input identity")
            self.check(result["candidate_pages"] == case["candidate_pages"], key + ": result candidate identity")
            self.binding(result["trace_path"], result["trace_sha256"], key + ": trace hash")
            trace = read(result["trace_path"])
            self.traces[sid, arm] = trace
            self.check(trace["input"] == {k: case["input"][k] for k in ("doc_id", "question")}, key + ": model-facing public input excludes ground truth")
            request_ids = [r["request_id"] for r in ledger if r["event"] == "start" and r["sample_id"] == sid]
            self.check(request_ids == result["request_ids"], key + ": terminal request IDs cover physical calls")
            events = trace.get("trace", [])
            candidates = [r for r in events if r["event"] == "candidates"]
            self.check(len(candidates) == 1 and candidates[0]["candidates"] == case["candidate_pages"], key + ": original common candidate trace")
            self.check(all(r["question_used"] == case["input"]["question"] for r in candidates), key + ": original retrieval question")
            stages, norms, qa_index = [], {"retrieval": [], "qa": []}, 0
            qa_responses = []
            for rid in request_ids:
                if rid not in starts or rid not in ends:
                    continue
                start, end = starts[rid], ends[rid]
                stage = start["stage"]
                stages.append(stage)
                self.check(start["arm"] == arm and start["sample_id"] == sid and start["plan_sha256"] == self.plan_hash, rid + ": ledger job identity")
                self.check(end.get("outcome") == "response_received", rid + ": settled known transport outcome")
                self.check(all(end.get(k) == v for k, v in start.items() if k != "event"), rid + ": end binds exact start")
                payload = self.wire(start, "request")
                response = self.wire(end, "response") if end.get("response_path") else None
                if payload is None:
                    continue
                seed = 20261022 + case["dataset_index"]
                temperature, top_p = (0.6, 0.95) if stage == "retrieval" else (0.1, 0.001)
                self.check(payload.get("model") == "docmemo-model" and payload.get("max_tokens") == 16384, rid + ": model/output cap")
                self.check(payload.get("seed") == result["seed"] == seed, rid + ": actual paired seed")
                self.check(payload.get("chat_template_kwargs", {}).get("enable_thinking") is False, rid + ": actual thinking disabled")
                self.check(payload.get("temperature") == temperature and payload.get("top_p") == top_p, rid + ": original sampling")
                self.check(not payload.get("stream") and payload.get("n", 1) == 1, rid + ": one nonstreamed sample")
                common = copy.deepcopy(payload)
                if stage == "retrieval":
                    expected, masked = self.expected_selection(arm, case)
                    self.check(payload["messages"] == [{"role": "user", "content": expected}], rid + ": entire original formatted summary input")
                    self.check(payload.get("top_k") == 20 and payload.get("min_p") == 0, rid + ": original retrieval sampler fields")
                    common["messages"] = [{"role": "user", "content": masked}]
                else:
                    self.check(payload.get("repetition_penalty") == 1.05, rid + ": original QA sampler fields")
                    common.pop("messages", None)
                    self.check_images(arm, sid, payload, start, trace, qa_index)
                    qa_index += 1
                    if response:
                        qa_responses.extend(response.get("choices", []))
                self.check(sha(encoded(common)) == start["common_payload_sha256"], rid + ": independently recomputed common request hash")
                norms[stage].append(common)
                if response:
                    choices = [{"index": c.get("index"), "finish_reason": c.get("finish_reason"), "message": c.get("message")} for c in response.get("choices", [])]
                    self.check(choices == end.get("choices", []) and response.get("usage") == end.get("usage"), rid + ": physical response/usage ledger")
            self.check(stages == sorted(stages, key=lambda value: 0 if value == "retrieval" else 1), key + ": retrieval precedes QA")
            self.check(all(stages.count(stage) <= 3 for stage in ("retrieval", "qa")) and len(stages) <= 6, key + ": explicit method retry budget")
            for stage in ("retrieval", "qa"):
                attempts = [starts[r]["stage_attempt"] for r in request_ids if r in starts and starts[r]["stage"] == stage]
                self.check(attempts == list(range(1, len(attempts) + 1)), key + ": physical stage attempts " + stage)
            self.normalized[sid, arm] = norms
            raw = next((e.get("raw_content") for e in reversed(events) if e["event"] == "qa_raw" and isinstance(e.get("raw_content"), str)), None)
            from src.t021_revision.response import extract_final

            if raw is not None:
                bound = [c for c in qa_responses if (c.get("message", {}).get("content") or "") == raw]
                self.check(bool(bound), key + ": QA raw bound to physical response")
                finish = bound[-1].get("finish_reason") if bound else None
                final = extract_final(raw, finish_reason=finish)
                self.check(final == result["final_extraction"] == trace["final_extraction"], key + ": independently reparsed v2 terminal")
                self.check(final["answer"] == result["predicted_answer"] and finish == result["final_finish_reason"], key + ": raw/prediction/finish binding")
                self.check(result["execution_status"] == ("success" if final["status"] == "success" else "failed"), key + ": execution status follows parser")
            else:
                self.check(result["execution_status"] == "failed" and not result["predicted_answer"], key + ": missing raw remains failure")
            self.counts["terminal_results"] += 1
        self.check(all(r["sample_id"] in sample_starts for r in starts.values()), arm + ": physical calls have sample starts")
        self.settled(all(r["sample_id"] in by_sid for r in starts.values()), arm + ": physical calls awaiting terminal samples")

    def paired(self):
        for sid in self.cases:
            if (sid, "local") not in self.results or (sid, "official") not in self.results:
                continue
            for stage in ("retrieval", "qa"):
                local = self.normalized[sid, "local"][stage]
                official = self.normalized[sid, "official"][stage]
                if local and official:
                    self.check(all(item == local[0] for item in local + official), sid + ": entire paired common payload " + stage)
            configs = [self.traces[sid, arm].get("config") for arm in ARMS]
            if all(configs):
                adjusted = [{k: v for k, v in c.items() if k not in ("summaries_dir", "output_dir", "source_commit")} for c in configs]
                self.check(adjusted[0] == adjusted[1], sid + ": same complete agent configuration except summary path")
            self.counts["paired_results"] += 1

    def judges(self):
        from evaluation.evaluate_responses import normalize_pages, process_item
        from src.t021.judge import valid_judgment
        from src.t023.grade import fingerprint

        scores = rows(self.output / "judgments.jsonl")
        keyed = {(r["sample_id"], r["arm"]): r for r in scores}
        self.check(len(keyed) == len(scores), "unique saved judge rows")
        journal = rows(self.output / "judge_requests.jsonl")
        starts = {r["request_id"]: r for r in journal if r["event"] == "request_start"}
        ends = {r["request_id"]: r for r in journal if r["event"] == "request_end"}
        self.check(len(starts) == sum(r["event"] == "request_start" for r in journal), "unique physical judge starts")
        self.check(ends.keys() <= starts.keys(), "every physical judge end has a start")
        self.settled(starts.keys() == ends.keys(), "live or unsettled physical judge requests")
        self.check(len(starts) <= 160, "physical judge budget")
        labels = {r["label"]: r for r in starts.values()}
        self.check(len(labels) == len(starts), "judge labels never retried")
        for key, score in keyed.items():
            sid, arm = key
            if not self.check(key in self.results, str(key) + ": judge has generation"):
                continue
            case, result = self.cases[sid], self.results[key]
            self.check(score["plan_sha256"] == self.plan_hash and score["generation_fingerprint"] == fingerprint(result, case), str(key) + ": judge generation fingerprint")
            self.check(score["predicted_answer"] == result["predicted_answer"], str(key) + ": judge exact final-only prediction")
            for field, expected in {"judge_model": "gpt-6-luna", "judge_max_tokens": 512,
                                    "judge_temperature": 0, "add_notanswerable": True,
                                    "evaluator_sha256": self.plan["config"]["evaluator_sha256"],
                                    "automatic_retry": False}.items():
                self.check(score.get(field) == expected, str(key) + ": judge setting " + field)
            source, raw = score["judgment_source"], score.get("raw_result")
            if result["execution_status"] == "failed":
                self.check(score["score"] == 0 and raw is None and score["execution_failure"], str(key) + ": transparent execution-zero overlay")
                continue
            self.check(valid_judgment(raw) and not score["unresolved_judge"] and not score["judge_truncated"], str(key) + ": valid raw judgment")
            self.check(raw is not None and raw.get("predicted_answer") == result["predicted_answer"] and raw.get("question") == case["input"]["question"] and raw.get("ground_truth") == case["input"]["answer"] and raw.get("doc_id") == case["input"]["doc_id"] and raw.get("evidence_pages") == case["input"].get("evidence_pages", []), str(key) + ": raw judge full identity")
            self.check(raw is not None and raw.get("score") == score["score"] == score["raw_judge_score"], str(key) + ": raw score binding")
            if source["kind"] in ("new_judge", "completed_journal_replay"):
                start = labels.get(source.get("label")) if source["kind"] == "new_judge" else starts.get(source.get("request_id"))
                if not self.check(bool(start), str(key) + ": physical judge origin exists"):
                    continue
                end = ends.get(start["request_id"])
                self.check(start["sdk_max_retries"] == 0 and start["payload_sha256"] == canonical(start["payload"]), str(key) + ": no hidden judge retry / payload hash")
                self.check(end is not None and end.get("success"), str(key) + ": physical judge received response")
                if not end or not end.get("success"):
                    continue
                outer = self

                class Replay:
                    called = False

                    def create(self, **payload):
                        self.called = True
                        outer.check(payload == start["payload"], str(key) + ": original evaluator regenerates physical judge input")
                        return as_object(end["response"])

                replay = Replay()
                sample = case["input"]
                exact = {(sample["doc_id"], sample["question"], normalize_pages(sample.get("evidence_pages", []))): sample}
                by_question = {(sample["doc_id"], sample["question"]): [sample]}
                with contextlib.redirect_stdout(io.StringIO()):
                    rebuilt = process_item({"input": sample, "final_answer": result["predicted_answer"], "processed_response": result["predicted_answer"]}, replay, "gpt-6-luna", exact, by_question, 512, 0., True)
                self.check(replay.called and rebuilt == raw, str(key) + ": saved raw judge replay exact")
                self.counts["judge_physical_replays"] += 1
            elif source["kind"] in ("T021_v2_exact_same_case_answer", "T023_existing_same_case_answer"):
                if source.get("file_sha256"):
                    self.binding(source["path"], source["file_sha256"], str(key) + ": reused judgment source hash")
                original = [r for r in rows(source["path"]) if r.get("sample_id") == sid and r.get("predicted_answer") == result["predicted_answer"] and r.get("raw_result") == raw]
                self.check(bool(original), str(key) + ": exact saved raw judgment reuse chain")
                self.counts["judge_reuse_rows"] += 1
            else:
                self.check(False, str(key) + ": recognized judgment origin")
        missing = sorted(set(self.results) - keyed.keys())
        if missing:
            self.pending.append({"ungraded_results": missing})
        for rid, start in starts.items():
            self.settled(any(s["judgment_source"].get("label") == start["label"] or s["judgment_source"].get("request_id") == rid for s in scores), f"judge request {rid}: terminal judgment pending or accounted")
        self.counts["judge_requests"] = len(starts)
        self.counts["judgment_rows"] = len(scores)

    def run(self):
        self.assets()
        for arm in ARMS:
            self.arm(arm)
        self.paired()
        self.judges()
        return {"version": "T023_independent_offline_audit_v1", "plan_sha256": self.plan_hash,
                "passed": not self.errors, "complete": not self.errors and not self.pending,
                "errors": self.errors, "pending": self.pending, "counts": dict(self.counts),
                "model_or_api_calls": 0, "normalized_retrieval_only_summary_diff": not self.errors,
                "render_subset": {"first_frozen_case_pairs": self.render_pairs,
                                  "unique_pdf_pages_rerendered": len(self.rendered)},
                "notes": ["Different selected QA pages/document summaries are permitted mediators.",
                          "Official empty summaries remain empty and are skipped by the unchanged formatter.",
                          "Actual normalized payloads are compared after replacing the entire independently reconstructed summary field.",
                          "No hidden SDK retries: frozen transport source forces max_retries=0; every HTTP send has a physical ledger pair."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--render-pairs", type=int, default=2)
    args = parser.parse_args()
    audit = Audit(args.output_dir.resolve(), args.render_pairs, args.allow_partial)
    try:
        result = audit.run()
    except Exception as exc:
        audit.errors.append(f"{type(exc).__name__}: {exc}")
        result = {"passed": False, "complete": False, "errors": audit.errors,
                  "pending": audit.pending, "counts": dict(audit.counts), "model_or_api_calls": 0}
    destination = args.output or args.output_dir / "audit.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: result.get(k) for k in ("passed", "complete", "counts", "errors")}, ensure_ascii=False))
    raise SystemExit(0 if result["passed"] and (args.allow_partial or result["complete"]) else 1)


if __name__ == "__main__":
    main()
