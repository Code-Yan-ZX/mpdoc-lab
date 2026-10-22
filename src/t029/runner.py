"""T029 full-cohort two-GPU attribution runner with a frozen bridge interface.

This is a fresh experiment, never a replacement for fixed T021/T028 results.
C=0 is the frozen official-side candidate list; its historical provenance and
the explicitly reconstructed failed-case exception are recorded by preparation.
This runner injects those lists and does not execute a fresh query encoder.
Full, identical generation requests are shared within a case/repetition/card. Both
logical exposures and the single physical generation are recorded explicitly.
No model/server is started by this module. The default command only verifies.
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from contextvars import ContextVar
import copy
import fcntl
import gzip
import hashlib
from io import BytesIO
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import threading
import time
import traceback
import uuid

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T029"
CURRENT = ContextVar("t029_recorder", default=None)
_INSTALLED = False
ARMS = tuple(f"s{s}c{c}p{p}" for s in (0, 1) for c in (0, 1) for p in (0, 1))


class OutcomeUnknown(BaseException):
    """A legacy ``except Exception`` must not silently retry uncertain HTTP."""


class BudgetExceeded(BaseException):
    """Stop before a forbidden physical request; never count it as a result."""


class AuditInvariantViolation(BaseException):
    """A transport/design violation must escape legacy error-to-None handlers."""


def require(condition, message):
    if not condition:
        raise ValueError(message)


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()


def sha(value):
    return hashlib.sha256(value).hexdigest()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def rows(path):
    path = Path(path)
    if not path.exists():
        return []
    with path.open("rb") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        data = handle.read()
    require(not data or data.endswith(b"\n"), f"Unsettled JSONL append: {path}")
    return [json.loads(line) for line in data.decode().splitlines() if line.strip()]


def append(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.write(encoded(value).decode() + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("xb") as handle:
        handle.write(encoded(value) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def wire(path, body):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "xb") as handle:
        handle.write(body)
    return dict(path=str(path), sha256=sha(body), stored_sha256=sha(path.read_bytes()))


def read_wire(spec):
    path = resolve(spec["path"])
    require(sha(path.read_bytes()) == spec["stored_sha256"], f"Stored wire changed: {path}")
    body = gzip.decompress(path.read_bytes())
    require(sha(body) == spec["sha256"], f"Uncompressed wire changed: {path}")
    return body


def bindings(value):
    if isinstance(value, dict):
        for path, spec in value.items():
            expected = spec.get("sha256") if isinstance(spec, dict) else spec
            if isinstance(expected, str):
                yield path, expected
    elif isinstance(value, list):
        for spec in value:
            if isinstance(spec, dict) and spec.get("path") and spec.get("sha256"):
                yield spec["path"], spec["sha256"]


def arm_values(arm):
    require(arm in ARMS, f"Unknown factorial arm: {arm}")
    return int(arm[1]), int(arm[3]), int(arm[5])


def public_input(case):
    source = case.get("input", case)
    return {key: source[key] for key in ("doc_id", "question")}


def generation_case(case):
    private = {"analysis_input", "input_sha256", "group", "historical_stratum", "historical_scores",
               "population_weight", "old_primary_stage", "old_cap_removed_pages", "selection_hash"}
    result = {key: value for key, value in case.items() if key not in private}
    result["input"] = public_input(case)
    return result


def job_id(sample_id, arm, replica):
    return f"r{replica}:{arm}:{sample_id}"


def job_dir(output, arm, replica):
    return Path(output) / "arms" / f"r{replica}" / arm


def planned_arms(plan, case, replica):
    mapping = case.get("replica_arms")
    require(isinstance(mapping, dict) and str(replica) in mapping, "Missing frozen per-replica arm list")
    return tuple(mapping[str(replica)])


def assigned_gpu(case, replica):
    original = case["gpu_assignment"]
    require(type(original) is int and original in (1, 2), "Invalid frozen case GPU assignment")
    require(replica in (1, 2, 3), "Unknown repetition identity")
    return 3 - original if replica == 2 else original


def endpoint_for(config, case, replica):
    return config["endpoints_by_gpu"][str(assigned_gpu(case, replica))].rstrip("/")


def planned_jobs(plan, cases):
    return {(case["sample_id"], replica, arm) for case in cases
            for replica in case["replicas"] for arm in planned_arms(plan, case, replica)}


def initialize_budget(output, plan_hash, limit):
    """Bind a small durable reservation counter to the inspected full ledger."""
    output = Path(output)
    with (output / ".budget.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        count = sum(event["event"] == "start" for event in rows(output / "physical_requests.jsonl"))
        path = output / "physical_budget.json"
        if path.exists():
            value = json.loads(path.read_text())
            require(value["plan_sha256"] == plan_hash and value["limit"] == limit and value["reserved"] == count,
                    "Physical reservation/ledger mismatch; inspect before resuming")
        else:
            save(path, dict(plan_sha256=plan_hash, limit=limit, reserved=count))


@contextmanager
def release_services_on_driver_failure(output, plan_hash):
    try:
        yield
    except BaseException as exc:
        # This outer context exits after both worker pools have waited for
        # already-running requests. Only then ask the owned services to stop.
        save(Path(output) / "generation_abort.json",
             dict(aborted=True, plan_sha256=plan_hash, error=repr(exc), unix=time.time(),
                  automatic_retry=False, explicit_inspection_required=True))
        raise


def bridge_module():
    from src.t029 import bridge
    return bridge


def seed_for(config, case, replica):
    return int(config["seed_base"]) + int(case["dataset_index"]) + int(replica) * int(config.get("seed_stride", 100000))


def expected_retrieval(public, candidate_pages, summary_path, prompt_path):
    pages = json.loads(resolve(summary_path).read_text())["pages"]
    included = {str(page): pages[str(page)] for page in candidate_pages if str(page) in pages}
    formatted = "".join(f"Page {page}: {data['summary']}\n\n"
                        for page, data in sorted(included.items(), key=lambda pair: int(pair[0]))
                        if data.get("summary"))
    return resolve(prompt_path).read_text().format(PAGE_SUMMARIES=formatted, USER_QUERY=public["question"])


def verify(output=OUT, *, document=None, ledger=True):
    output = Path(output)
    plan_path = output / "plan.json"
    plan = json.loads(plan_path.read_text())
    freeze = json.loads((output / "freeze.json").read_text())
    plan_hash = sha(plan_path.read_bytes())
    require(freeze["plan_sha256"] == plan_hash, "Plan does not match independent freeze")
    require(freeze["cohort_sha256"] == sha((output / "cohort.jsonl").read_bytes()), "Cohort changed")
    cases = rows(output / "cohort.jsonl")
    require(cases and len({case["sample_id"] for case in cases}) == len(cases), "Empty/duplicate cohort")
    source_bindings = list(bindings(freeze.get("sources"))) + list(bindings(freeze.get("source_sha256")))
    required = ("src/t029/runner.py", "src/t029/runtime.py", "src/t029/bridge.py", "src/t029/prepare.py",
                "src/t021/baselines.py", "src/t021_revision/response.py")
    for name in required:
        require(any(resolve(path) == ROOT / name for path, _ in source_bindings), f"Executable not frozen: {name}")
    for path, expected in source_bindings:
        require(sha(resolve(path).read_bytes()) == expected, f"Frozen source changed: {path}")
    resources = dict((str(resolve(path)), expected) for path, expected in bindings(freeze.get("resources")))
    require(resources, "No frozen external resources")
    config = plan["config"]
    require(config["endpoints_by_gpu"] == {"1": "http://127.0.0.1:8051/v1", "2": "http://127.0.0.1:8052/v1"},
            "Only the two frozen isolated local endpoints are allowed")
    require(config.get("model", "docmemo-model") == "docmemo-model", "Frozen model alias differs")
    require(config["max_tokens"] == 16384 and config["max_iter"] == 2 and config["max_call_retries"] == 1,
            "Common output budget, effective prefix or attempt count changed")
    require(config.get("seed_stride") == 0, "All declared repetitions must transmit the same case seed")
    require(set(config["summary_dirs_by_level"]) == {"0", "1"}, "Need both summary resources")
    require(set(config["candidate_cache_paths_by_level"]) == {"0", "1"}, "Need both frozen candidate lists")
    require(config["repeats"] and len(set(config["repeats"])) == len(config["repeats"])
            and all(type(replica) is int and replica > 0 for replica in config["repeats"]), "Invalid repetitions")
    arms = tuple(plan["arms"])
    require(set(ARMS) <= set(arms) and len(set(arms)) == len(arms)
            and all(re.fullmatch(r"[A-Za-z0-9_]+", value) for value in arms), "Invalid frozen dynamic arm list")
    expected_jobs = planned_jobs(plan, cases)
    require(plan["expected_jobs"] == len(expected_jobs), "Expected job count differs from exact frozen cells")
    require(0 < config["max_physical_calls"] <= 2 * len(expected_jobs), "Invalid hard call budget")
    caches = {}
    for level, path in config["candidate_cache_paths_by_level"].items():
        path = resolve(path)
        require(str(path) in resources and sha(path.read_bytes()) == resources[str(path)], "Unbound/changed candidate cache")
        payload = json.loads(path.read_text())
        caches[level] = payload.get("entries", payload)
    checked = set()
    for case in cases:
        require(case.get("replicas", config["repeats"]) and
                set(case.get("replicas", config["repeats"])) <= set(config["repeats"]), "Invalid per-case repetitions")
        require(1 in case["replicas"] and planned_arms(plan, case, 1) == arms, "Every primary case requires all frozen arms")
        for replica in case["replicas"]:
            require(set(planned_arms(plan, case, replica)) <= set(arms)
                    and len(set(planned_arms(plan, case, replica))) == len(planned_arms(plan, case, replica)), "Invalid per-case arm subset")
            assigned_gpu(case, replica)
            if replica in (2, 3):
                require(planned_arms(plan, case, replica) == ("s0c0p0", "s1c1p0", "s1c1p1", "docmemo_native"),
                        "Repetition endpoint set differs")
        public = public_input(case)
        if document is not None and public["doc_id"] != document:
            continue
        require(set(case["candidate_pages_by_level"]) == {"0", "1"}, "Case missing candidate levels")
        key = hashlib.sha1(f"{public['doc_id']}\n{public['question']}".encode()).hexdigest()
        paths = [ROOT / "data/MMLongBench/documents" / public["doc_id"]]
        text_path = ROOT / "data/MMLongBench/text_doc" / public["doc_id"].replace(".pdf", ".txt")
        if text_path.exists():
            paths.append(text_path)
        for level in ("0", "1"):
            record = caches[level][key]
            actual = record.get("top_pages", []) if isinstance(record, dict) else record
            actual = [int(page) for page in actual[:30]]
            require(actual and actual == case["candidate_pages_by_level"][level], f"Candidate mismatch {case['sample_id']}/{level}")
            require(len(set(actual)) == len(actual) and all(page > 0 for page in actual), "Invalid candidate labels")
            paths.append(resolve(config["summary_dirs_by_level"][level]) / (public["doc_id"] + ".json"))
        for path in paths:
            name = str(path.resolve())
            require(name in resources, f"Unbound actual input: {path}")
            if name not in checked:
                require(sha(path.read_bytes()) == resources[name], f"Frozen resource changed: {path}")
                checked.add(name)
    if ledger:
        abort_path = output / "generation_abort.json"
        if abort_path.exists():
            abort = json.loads(abort_path.read_text())
            require(not (abort.get("aborted") and abort.get("plan_sha256") == plan_hash),
                    "Previous driver abort requires explicit inspection before resuming")
        physical = rows(output / "physical_requests.jsonl")
        starts = {event["request_id"]: event for event in physical if event["event"] == "start"}
        ends = {event["request_id"]: event for event in physical if event["event"] == "end"}
        require(len(starts) == sum(event["event"] == "start" for event in physical), "Duplicate physical start")
        require(len(ends) == sum(event["event"] == "end" for event in physical), "Duplicate physical end")
        require(starts.keys() == ends.keys(), "Unsettled HTTP; explicit inspection required")
        require(all(event.get("outcome") != "unknown" for event in ends.values()), "Unknown HTTP; explicit inspection required")
        require(all(event["plan_sha256"] == plan_hash for event in physical), "Physical ledger plan mismatch")
        require(len(starts) <= config["max_physical_calls"], "Physical hard budget exceeded")
        budget_path = output / "physical_budget.json"
        if budget_path.exists():
            budget = json.loads(budget_path.read_text())
            require(budget["plan_sha256"] == plan_hash and budget["limit"] == config["max_physical_calls"]
                    and budget["reserved"] == len(starts), "Physical reservation counter differs from settled ledger")
        allowed = {case["sample_id"] for case in cases}
        for replica in config["repeats"]:
            for arm in arms:
                destination = job_dir(output, arm, replica)
                results = rows(destination / "results.jsonl")
                done = {row["sample_id"] for row in results}
                permitted = {case["sample_id"] for case in cases if replica in case["replicas"]
                             and arm in planned_arms(plan, case, replica)}
                require(len(done) == len(results) and done <= permitted, "Duplicate/out-of-cohort result")
                require(all(row["plan_sha256"] == plan_hash and row["arm"] == arm and row["replica"] == replica for row in results), "Result identity changed")
                for row in results:
                    case = next(case for case in cases if case["sample_id"] == row["sample_id"])
                    require(row["gpu_id"] == assigned_gpu(case, replica) and row["endpoint"] == endpoint_for(config, case, replica),
                            "Result GPU/endpoint assignment changed")
                samples = rows(destination / "samples.jsonl")
                began = [event["sample_id"] for event in samples if event["event"] == "start"]
                ended = [event["sample_id"] for event in samples if event["event"] == "end"]
                require(len(began) == len(set(began)) and len(ended) == len(set(ended)), "Duplicate sample journal")
                require(set(began) == set(ended) == done, "Unsettled job; inspect before resume")
                logical = rows(destination / "requests.jsonl")
                ls = {event["logical_id"] for event in logical if event["event"] == "start"}
                le = {event["logical_id"] for event in logical if event["event"] == "end"}
                require(ls == le, "Unsettled logical exposure")
                require(all(event["sample_id"] in done for event in logical), "Request lacks terminal result")
    return plan, plan_hash, cases


def stage_provider(arm=None):
    if arm is not None and arm not in ARMS:
        provider = getattr(bridge_module(), "stage_provider", None)
        if provider is not None:
            value = provider()
            if value in ("retrieval", "qa"):
                return value
    from src.t021 import baselines
    for event in reversed(baselines._EVENTS or []):
        if event["event"] == "qa_input":
            return "qa"
        if event["event"] == "candidates":
            return "retrieval"
    return None


def image_specs(payload):
    result = []
    for message in payload.get("messages", []):
        if not isinstance(message.get("content"), list):
            continue
        for part in message["content"]:
            if part.get("type") == "image_url":
                url = part.get("image_url", {}).get("url", "")
                require(url.startswith("data:") and ";base64," in url, "Only inline local images allowed")
                body = base64.b64decode(url.split(";base64,", 1)[1], validate=True)
                result.append(dict(sha256=sha(body), bytes=len(body)))
    return result


def canonicalize_images(payload):
    """Re-encode RGB PNG bytes identically without altering pixels/geometry.

    This common, predeclared transport step removes compression/metadata-only
    differences. It never resizes, flattens alpha, converts color spaces or
    fetches images. Both original and actual wire-image identities are logged.
    """
    from PIL import Image
    provenance = []
    for message in payload.get("messages", []):
        if not isinstance(message.get("content"), list):
            continue
        for part in message["content"]:
            if part.get("type") != "image_url":
                continue
            url = part.get("image_url", {}).get("url", "")
            require(url.startswith("data:image/png;base64,"), "Only inline original PNG images are allowed")
            original = base64.b64decode(url.split(";base64,", 1)[1], validate=True)
            with Image.open(BytesIO(original)) as opened:
                require(opened.format == "PNG" and opened.mode == "RGB", "Canonical PNG input must already be RGB; no alpha/color conversion allowed")
                require(not opened.info.get("icc_profile") and opened.info.get("transparency") is None,
                        "Unsupported color profile/transparency must not be silently discarded")
                opened.load()
                size = opened.size
                pixels = opened.tobytes()
            clean = Image.frombytes("RGB", size, pixels)
            buffer = BytesIO()
            clean.save(buffer, format="PNG", optimize=False, compress_level=6)
            canonical = buffer.getvalue()
            with Image.open(BytesIO(canonical)) as reopened:
                require(reopened.mode == "RGB" and reopened.size == size and reopened.tobytes() == pixels,
                        "Canonical PNG changed RGB pixels or geometry")
            part["image_url"]["url"] = "data:image/png;base64," + base64.b64encode(canonical).decode()
            provenance.append(dict(original_png_sha256=sha(original), canonical_png_sha256=sha(canonical),
                                   decoded_rgb_sha256=sha(pixels), decodedRGBpixelhash=sha(pixels),
                                   width=size[0], height=size[1], mode="RGB",
                                   original_png_bytes=len(original), canonical_png_bytes=len(canonical)))
    return provenance


class Recorder:
    def __init__(self, output, plan, plan_hash, case, arm, replica):
        self.output, self.plan, self.config = Path(output), plan, plan["config"]
        self.plan_hash, self.case, self.arm, self.replica = plan_hash, case, arm, replica
        self.sample_id = case["sample_id"]
        self.job = job_id(self.sample_id, arm, replica)
        self.destination = job_dir(output, arm, replica)
        self.art = resolve(self.config.get("artifact_dir", "/home/yzx/doct/artifacts/T029"))
        self.seed = seed_for(self.config, case, replica)
        self.gpu = assigned_gpu(case, replica)
        self.endpoint = endpoint_for(self.config, case, replica)
        self.stage_calls = dict(retrieval=0, qa=0)
        self.records = []
        if arm in ARMS:
            s, c, p = arm_values(arm)
            self.cap = 9 if p else 0
            self.summary_path = resolve(self.config["summary_dirs_by_level"][str(s)]) / (public_input(case)["doc_id"] + ".json")
            self.candidate_pages = case["candidate_pages_by_level"][str(c)]
            self.expected_prompt = expected_retrieval(public_input(case), self.candidate_pages, self.summary_path,
                                                    self.config.get("retrieval_prompt", "prompts/page_retrieval_prompt.txt"))
            self.arm_context = dict(max_pages=self.cap, summary_resource_path=str(self.summary_path),
                                    candidate_pages=self.candidate_pages, factors=dict(S=s, C=c, P=p))
        else:
            context = bridge_module().request_context(arm=arm, config=self.config, case=generation_case(case))
            require(isinstance(context, dict), "Bridge request context must be a mapping")
            self.arm_context = context
            self.cap = int(context.get("max_pages", 0))
            self.summary_path = resolve(context["summary_resource_path"]) if context.get("summary_resource_path") else None
            self.candidate_pages = context.get("candidate_pages")
            self.expected_prompt = None

    def normalize(self, request):
        stage = stage_provider(self.arm)
        require(stage in self.stage_calls, "Untraced generation stage")
        self.stage_calls[stage] += 1
        require(self.stage_calls[stage] <= 1, "Single-attempt stage budget exceeded")
        require(str(request.url) == self.endpoint + "/chat/completions", "Unfrozen or wrong-card endpoint")
        original = json.loads(request.content)
        payload = copy.deepcopy(original)
        payload.update(model=self.config.get("model", "docmemo-model"), max_tokens=self.config["max_tokens"], seed=self.seed)
        payload.pop("max_completion_tokens", None)
        payload["chat_template_kwargs"] = dict(payload.get("chat_template_kwargs") or {}, enable_thinking=False)
        require(not payload.get("stream") and payload.get("n", 1) == 1, "Only one nonstreamed completion allowed")
        temperature, top_p = (0.6, 0.95) if stage == "retrieval" else (0.1, 0.001)
        require(payload.get("temperature") == temperature and payload.get("top_p") == top_p, "Original sampling changed")
        image_provenance = canonicalize_images(payload)
        if self.arm not in ARMS:
            bridge_module().validate_request(payload=payload, stage=stage, public=public_input(self.case),
                                             case=generation_case(self.case), arm=self.arm, config=self.config)
        elif stage == "retrieval":
            require(payload.get("messages") == [dict(role="user", content=self.expected_prompt)], "Actual retrieval formatter differs from frozen inputs")
        found = image_specs(payload)
        require(not found if stage == "retrieval" else (not self.cap or len(found) <= self.cap), "Stage image budget changed")
        return stage, original, payload, found, image_provenance

    def generate(self, request, actual_send):
        try:
            return self._generate(request, actual_send)
        except Exception as exc:
            raise AuditInvariantViolation(f"T029 request invariant failed: {exc}") from exc

    def _generate(self, request, actual_send):
        import httpx
        stage, original, payload, found, image_provenance = self.normalize(request)
        body = encoded(payload)
        request_hash = sha(body)
        # Deliberately scope reuse to one actual case/repetition. Repetitions
        # always generate separately, even if an accidental seed were equal.
        key = sha(encoded(dict(plan=self.plan_hash, replica=self.replica, sample=self.sample_id,
                               gpu_id=self.gpu, stage=stage, endpoint=self.endpoint, body_sha256=request_hash)))
        cache_path = self.output / "response_cache" / (key + ".json")
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        logical_id = "t029l-" + uuid.uuid4().hex
        base = dict(logical_id=logical_id, job_id=self.job, sample_id=self.sample_id, arm=self.arm,
                    replica=self.replica, seed=self.seed, plan_sha256=self.plan_hash, stage=stage,
                    gpu_id=self.gpu, endpoint=self.endpoint,
                    request_sha256=request_hash, payload_cache_key=key, image_count=len(found), images=found,
                    image_provenance=image_provenance,
                    max_tokens=self.config["max_tokens"], temperature=payload["temperature"], top_p=payload["top_p"],
                    original_model=original.get("model"), original_seed=original.get("seed"),
                    original_max_tokens=original.get("max_tokens"), enable_thinking=False)
        append(self.destination / "requests.jsonl", dict(base, event="start", unix=time.time()))
        with cache_path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if cache_path.exists():
                cached = json.loads(cache_path.read_text())
                require(cached["request_sha256"] == request_hash and cached["plan_sha256"] == self.plan_hash,
                        "Shared response cache identity mismatch")
                require(read_wire(cached["request_wire"]) == body, "Shared request bytes differ")
                response_body = read_wire(cached["response_wire"])
                response = httpx.Response(cached["status_code"], content=response_body,
                                          headers=cached.get("response_headers", {}), request=request)
                completed = dict(base, event="end", unix=time.time(), physical=False, reused=True,
                                 physical_request_id=cached["physical_request_id"], outcome="response_received",
                                 request_wire=cached["request_wire"], response_wire=cached["response_wire"],
                                 status_code=cached["status_code"], elapsed_seconds=0,
                                 usage=cached.get("usage"), choices=cached.get("choices"))
            else:
                rid = "t029p-" + uuid.uuid4().hex
                request_wire = wire(self.art / "wire" / (rid + ".request.json.gz"), body)
                start = dict(base, event="start", request_id=rid, physical_request_id=rid, unix=time.time(),
                             request_wire=request_wire, url=str(request.url))
                with (self.output / ".budget.lock").open("a") as budget_lock:
                    fcntl.flock(budget_lock, fcntl.LOCK_EX)
                    budget_path = self.output / "physical_budget.json"
                    require(budget_path.exists(), "Driver must initialize the inspected physical budget before any worker")
                    budget = json.loads(budget_path.read_text())
                    require(budget["plan_sha256"] == self.plan_hash and budget["limit"] == self.config["max_physical_calls"],
                            "Physical reservation identity changed")
                    if budget["reserved"] >= self.config["max_physical_calls"]:
                        raise BudgetExceeded("Frozen physical-call hard limit exhausted")
                    # Reserve durably before writing the physical start. An
                    # interrupted reservation can consume an unused slot but
                    # can never let the configured physical-call limit overrun.
                    budget.update(reserved=budget["reserved"] + 1, last_reserved_request_id=rid)
                    save(budget_path, budget)
                    append(self.output / "physical_requests.jsonl", start)
                headers = dict(request.headers)
                headers.pop("content-length", None)
                actual = httpx.Request(request.method, request.url, headers=headers, content=body, extensions=request.extensions)
                began = time.monotonic()
                try:
                    response = actual_send(actual)
                    response.read()
                except BaseException as exc:
                    append(self.output / "physical_requests.jsonl", dict(start, event="end", outcome="unknown",
                                                                        elapsed_seconds=time.monotonic() - began, error=repr(exc)))
                    raise OutcomeUnknown(f"Uncertain HTTP {rid}; inspect before resuming") from exc
                response_wire = wire(self.art / "wire" / (rid + ".response.json.gz"), response.content)
                try:
                    data = response.json()
                except ValueError:
                    data = {}
                completed = dict(base, event="end", unix=time.time(), physical=True, reused=False,
                                 physical_request_id=rid, request_id=rid, outcome="response_received",
                                 request_wire=request_wire, response_wire=response_wire, status_code=response.status_code,
                                 elapsed_seconds=time.monotonic() - began, usage=data.get("usage"),
                                 choices=data.get("choices"), server_error=data.get("error"))
                append(self.output / "physical_requests.jsonl", completed)
                # The record is published only after a durable terminal physical
                # event. An interrupted start can never become a reusable answer.
                save(cache_path, dict(completed, response_headers={"content-type": response.headers.get("content-type", "application/json")}))
            append(self.destination / "requests.jsonl", completed)
            self.records.append(completed)
            return response

    def summary(self):
        physical = [record for record in self.records if record["physical"]]
        def usage(records, field):
            return sum((record.get("usage") or {}).get(field, 0) for record in records)
        return dict(logical_calls=len(self.records), physical_calls=len(physical), reused_calls=len(self.records) - len(physical),
                    prompt_tokens=usage(physical, "prompt_tokens"), completion_tokens=usage(physical, "completion_tokens"),
                    total_tokens=usage(physical, "total_tokens"), logical_prompt_tokens=usage(self.records, "prompt_tokens"),
                    logical_completion_tokens=usage(self.records, "completion_tokens"),
                    logical_reading_pages=sum(record["image_count"] for record in self.records),
                    physical_reading_pages=sum(record["image_count"] for record in physical),
                    unknown_usage_calls=sum(not record.get("usage") for record in physical), stage_calls=self.stage_calls,
                    physical_request_ids=[record["physical_request_id"] for record in physical],
                    logical_physical_bindings=[dict(stage=record["stage"], request_id=record["physical_request_id"],
                                                    reused=record["reused"], request_sha256=record["request_sha256"])
                                              for record in self.records])


def install_transport():
    global _INSTALLED
    if _INSTALLED:
        return
    import httpx
    import openai
    old_send = httpx.Client.send
    old_async = httpx.AsyncClient.send

    def send(client, request, *args, **kwargs):
        if not request.url.path.endswith("/chat/completions"):
            return old_send(client, request, *args, **kwargs)
        recorder = CURRENT.get()
        require(recorder is not None, "Unrecorded generation refused")
        return recorder.generate(request, lambda actual: old_send(client, actual, *args, **kwargs))

    async def async_send(client, request, *args, **kwargs):
        if request.url.path.endswith("/chat/completions"):
            # Existing SimpleDoc runs synchronously. Refuse an uninstrumented
            # future async path instead of losing physical accounting.
            raise AuditInvariantViolation("Unfrozen asynchronous generation refused")
        return await old_async(client, request, *args, **kwargs)

    httpx.Client.send, httpx.AsyncClient.send = send, async_send
    for cls in (openai.OpenAI, openai.AsyncOpenAI):
        original_init = cls.__init__
        asynchronous = cls is openai.AsyncOpenAI

        def init(self, *args, _original=original_init, _async=asynchronous, **kwargs):
            kwargs["max_retries"] = 0
            if kwargs.get("http_client") is None:
                client_class = httpx.AsyncClient if _async else httpx.Client
                kwargs["http_client"] = client_class(trust_env=False, timeout=kwargs.get("timeout", 600))
            _original(self, *args, **kwargs)
        cls.__init__ = init
    _INSTALLED = True


def worker(output, arm, sample_id, replica):
    initial = next(case for case in rows(Path(output) / "cohort.jsonl") if case["sample_id"] == sample_id)
    public = public_input(initial)
    plan, plan_hash, cases = verify(output, document=public["doc_id"], ledger=False)
    config = plan["config"]
    require(replica in config["repeats"], "Repetition outside frozen plan")
    case = next(case for case in cases if case["sample_id"] == sample_id)
    require(replica in case.get("replicas", config["repeats"]), "Repetition not frozen for this case")
    require(arm in planned_arms(plan, case, replica), "Arm not frozen for this case/repetition")
    destination = job_dir(output, arm, replica)
    require(sample_id not in {event["sample_id"] for event in rows(destination / "samples.jsonl")}, "Prior sample event; explicit inspection required")
    from src.t021 import baselines
    from src.t021_revision.response import extract_final
    install_transport()
    original_args = baselines._args
    if arm in ARMS:
        s, c, p = arm_values(arm)

        def frozen_args(method, base_url, model, max_tokens, seed):
            args = original_args(method, base_url, model, max_tokens, seed)
            args.summaries_dir = str(resolve(config["summary_dirs_by_level"][str(s)]))
            args.query_top_pages_file = str(resolve(config["candidate_cache_paths_by_level"][str(c)]))
            args.max_iter = args.max_rounds = 2
            args.max_call_retries = 1
            args.max_pages = 9 if p else 0
            require(args.max_page_retrieval == 30 and args.image_dpi == 150 and args.cache_seed is None,
                    "Original candidate/render/response-cache settings changed")
            require(args.use_embedding_based_retrieval and not any((args.use_maxsim_scores, args.force_top5_maxsim, args.maxsim_budget_replace)), "Extra retrieval feature enabled")
            return args

        baselines._args = frozen_args
    recorder = Recorder(output, plan, plan_hash, case, arm, replica)
    start = time.monotonic()
    base = dict(sample_id=sample_id, arm=arm, replica=replica, job_id=recorder.job, plan_sha256=plan_hash,
                gpu_id=recorder.gpu, endpoint=recorder.endpoint)
    append(destination / "samples.jsonl", dict(base, event="start", unix=time.time()))
    token = CURRENT.set(recorder)
    error = None
    try:
        try:
            if arm in ARMS:
                trace = baselines.run_one(public, "sdp", destination, base_url=recorder.endpoint,
                                          model=config.get("model", "docmemo-model"), max_tokens=config["max_tokens"],
                                          sample_id=sample_id, seed=recorder.seed)
            else:
                trace = bridge_module().run_arm(public=public, arm=arm, config=config, output_dir=destination,
                                               base_url=recorder.endpoint, model=config.get("model", "docmemo-model"),
                                               max_tokens=config["max_tokens"], sample_id=sample_id,
                                               seed=recorder.seed, case=generation_case(case))
        except Exception:
            error = traceback.format_exc()
            trace = dict(trace=copy.deepcopy(baselines._EVENTS or []), input=public)
    finally:
        CURRENT.reset(token)
    # Even a length completion remains available for the same v2 parser used
    # by the fixed historical scores. Legacy wrappers may discard that text.
    qa_records = [record for record in recorder.records if record["stage"] == "qa"]
    qa_record = qa_records[-1] if qa_records else None
    choices = (qa_record.get("choices") or []) if qa_record else []
    finish = choices[0].get("finish_reason") if choices else None
    raw = ((choices[0].get("message") or {}).get("content") or "") if choices else ""
    final = extract_final(raw, finish_reason=finish)
    events = trace.get("trace", [])
    if arm in ARMS:
        summary_pages = json.loads(recorder.summary_path.read_text())["pages"]
        expected_candidates = [page for page in recorder.candidate_pages if str(page) in summary_pages]
        for event in events:
            if event["event"] == "candidates":
                require(event["candidates"] == expected_candidates, "Actual candidate input differs from freeze")
                event["original_adapter_candidate_source"] = event.get("candidate_source")
                event["candidate_source"] = "frozen_official_side_candidates_injected" if c == 0 else "historical_local_cached_injected"
    summary_resource = str(recorder.summary_path) if recorder.summary_path else None
    factors = recorder.arm_context.get("factors")
    trace.update(base, factors=factors, max_pages=recorder.cap, arm_context=recorder.arm_context,
                 actual_online_encoder_executed=False, seed=recorder.seed, terminal_parser="t021_terminal_v2",
                 final_extraction=final, final_answer=final["answer"], final_finish_reason=finish,
                 summary_resource_path=summary_resource, candidate_pages=recorder.candidate_pages,
                 error=error, **recorder.summary())
    trace_path = destination / "traces" / (sample_id + ".json")
    require(not trace_path.exists(), "Existing trace must not be overwritten")
    save(trace_path, trace)
    qa_inputs = [event for event in events if event["event"] == "qa_input"]
    result = dict(base, input=public, dataset_index=case["dataset_index"], factors=factors, arm_context=recorder.arm_context,
                  seed=recorder.seed, predicted_answer=final["answer"], final_extraction=final,
                  execution_status="success" if final["status"] == "success" else "failed",
                  final_finish_reason=finish, final_truncated=finish == "length", error=error,
                  trace_path=str(trace_path), trace_sha256=sha(trace_path.read_bytes()),
                  pages_for_qa=qa_inputs[-1]["pages_for_qa"] if qa_inputs else [],
                  candidate_pages=recorder.candidate_pages, summary_resource_path=summary_resource,
                  elapsed_seconds=time.monotonic() - start, **recorder.summary())
    append(destination / "results.jsonl", result)
    append(destination / "samples.jsonl", dict(base, event="end", unix=time.time()))
    print(json.dumps({key: result[key] for key in ("job_id", "execution_status", "physical_calls", "reused_calls", "elapsed_seconds")}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--run", action="store_true", help="Execute only after an independent freeze exists")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--workers", type=int, choices=(1, 2, 4), default=4,
                        help="Concurrent cases per GPU; default4 means up to8 total")
    parser.add_argument("--sample-ids", nargs="+")
    parser.add_argument("--replica", type=int, nargs="+")
    parser.add_argument("--worker-arm")
    parser.add_argument("--worker-sample")
    parser.add_argument("--worker-replica", type=int)
    args = parser.parse_args()
    output = args.output.resolve()
    if args.worker_arm:
        require(args.worker_sample and args.worker_replica is not None, "Incomplete isolated worker identity")
        require(args.run, "Worker execution requires --run")
        worker(output, args.worker_arm, args.worker_sample, args.worker_replica)
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan, plan_hash, cases = verify(output)
        if not args.run or args.verify_only:
            print(json.dumps(dict(verified=True, cases=len(cases), arms=plan["arms"],
                                  expected_jobs=plan["expected_jobs"], repeats=plan["config"]["repeats"], plan_sha256=plan_hash)))
            return
        selected = cases
        if args.sample_ids:
            require(len(set(args.sample_ids)) == len(args.sample_ids), "Duplicate smoke identity")
            require(set(args.sample_ids) <= {case["sample_id"] for case in cases}, "Smoke identity outside frozen cohort")
            selected = [case for case in cases if case["sample_id"] in set(args.sample_ids)]
        repetitions = args.replica or plan["config"]["repeats"]
        require(len(set(repetitions)) == len(repetitions) and set(repetitions) <= set(plan["config"]["repeats"]), "Repetition outside freeze")
        logs = output / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        original_index = {case["sample_id"]: index for index, case in enumerate(cases)}
        initialize_budget(output, plan_hash, plan["config"]["max_physical_calls"])
        stop_requested = threading.Event()
        known_done = {(row["sample_id"], row["replica"], row["arm"])
                      for repetition in plan["config"]["repeats"] for arm in plan["arms"]
                      for row in rows(job_dir(output, arm, repetition) / "results.jsonl")}
        cases_by_id = {case["sample_id"]: case for case in cases}

        def run_case(case, replica):
            sid = case["sample_id"]
            arms = planned_arms(plan, case, replica)
            offset = (original_index[sid] + replica - 1) % len(arms)
            order = arms[offset:] + arms[:offset]
            completed_keys = []
            for arm in order:
                if stop_requested.is_set():
                    return completed_keys
                destination = job_dir(output, arm, replica)
                if (sid, replica, arm) in known_done:
                    completed_keys.append((sid, replica, arm))
                    continue
                command = [sys.executable, "-m", "src.t029.runner", "--output", str(output), "--run",
                           "--worker-arm", arm, "--worker-sample", sid, "--worker-replica", str(replica)]
                environment = dict(os.environ, CUDA_VISIBLE_DEVICES="")
                for key in ("ALL_PROXY", "all_proxy", "HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy"):
                    environment.pop(key, None)
                log_path = logs / f"r{replica}_{arm}_{sid}.log"
                with log_path.open("ab") as handle:
                    completed = subprocess.run(command, cwd=ROOT, env=environment, stdout=handle, stderr=subprocess.STDOUT)
                if completed.returncode != 0:
                    stop_requested.set()
                    raise RuntimeError(f"Worker stopped {arm}/{sid}/r{replica}; inspect {log_path} before resume")
                result = next(row for row in rows(destination / "results.jsonl") if row["sample_id"] == sid)
                completed_keys.append((sid, replica, arm))
                print(json.dumps({key: result[key] for key in ("job_id", "execution_status", "physical_calls", "reused_calls", "elapsed_seconds")}), flush=True)
            return completed_keys

        def mark_card_complete(gpu):
            assigned = {job for job in planned_jobs(plan, cases)
                        if assigned_gpu(cases_by_id[job[0]], job[1]) == gpu}
            if assigned <= known_done:
                save(output / f"generation_complete_gpu{gpu}.json",
                     dict(completed=True, gpu=gpu, plan_sha256=plan_hash,
                          expected_jobs=len(assigned), completed_unix=time.time()))

        # Separate per-card pools enforce the declared per-GPU concurrency.
        # Each case/repetition runs its frozen arms sequentially on one card.
        with release_services_on_driver_failure(output, plan_hash), ThreadPoolExecutor(max_workers=args.workers) as pool1, ThreadPoolExecutor(max_workers=args.workers) as pool2:
            pools = {1: pool1, 2: pool2}
            pending = {pools[assigned_gpu(case, replica)].submit(run_case, case, replica):
                       (case["sample_id"], replica, assigned_gpu(case, replica))
                       for replica in repetitions for case in selected if replica in case["replicas"]}
            remaining = {gpu: sum(job[2] == gpu for job in pending.values()) for gpu in pools}
            try:
                for future in as_completed(pending):
                    known_done.update(future.result())
                    gpu = pending[future][2]
                    remaining[gpu] -= 1
                    if remaining[gpu] == 0:
                        mark_card_complete(gpu)
            except BaseException:
                stop_requested.set()
                for future in pending:
                    future.cancel()
                raise
        verify(output)
        all_done = {(row["sample_id"], row["replica"], row["arm"])
                    for repetition in plan["config"]["repeats"] for arm in plan["arms"]
                    for row in rows(job_dir(output, arm, repetition) / "results.jsonl")}
        expected = planned_jobs(plan, cases)
        if all_done == expected:
            save(output / "generation_complete.json", dict(completed=True, plan_sha256=plan_hash,
                                                            expected_jobs=len(expected), completed_unix=time.time()))
        physical = rows(output / "physical_requests.jsonl")
        ends = [event for event in physical if event["event"] == "end"]
        print(json.dumps(dict(plan_sha256=plan_hash, selected_cases=len(selected), repeats=repetitions,
                              physical_calls=len(ends), total_tokens=sum((event.get("usage") or {}).get("total_tokens", 0) for event in ends))), flush=True)


if __name__ == "__main__":
    main()
