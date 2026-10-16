"""Resumable T015 smoke -> pilot -> frozen gate -> optional full study driver.

This executable launches real local inference/judging only when explicitly run.
It never restarts a live process because of an observation timeout. Servers are
adopted only from study-owned records and checked against /proc before cleanup.
No report writing, commits, remote messages, or unrelated process termination.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import build_opener, ProxyHandler, Request
from urllib.error import HTTPError, URLError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.t015.validate_smoke import ARMS, POLICIES, audit_run, read_rows, unique_rows

ALL_ARMS = ("F0", "F1", "O0", "O1", "G1", "C1")
DEFAULT_PYTHON = Path("/home/yzx/doct/artifacts/envs/mpdoc/bin/python")
MODEL_PATH = "/home/yzx/doct/artifacts/models/Qwen3.5-9B"
HTTP = build_opener(ProxyHandler({}))


def atomic_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def read_json(path: Path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def proc_info(pid: int) -> dict | None:
    """Read kernel process identity; zombies count as terminal, never live."""
    try:
        directory = Path("/proc") / str(int(pid))
        tail = (directory / "stat").read_text().rsplit(")", 1)[1].split()
        if tail[0] in ("Z", "X"):
            return None
        cmdline = (directory / "cmdline").read_bytes().decode().split("\0")
        return {"pid": int(pid), "state": tail[0], "pgid": int(tail[2]),
                "start_ticks": int(tail[19]), "cmdline": [part for part in cmdline if part]}
    except (FileNotFoundError, ProcessLookupError):
        return None
    except (OSError, ValueError, IndexError) as exc:
        raise RuntimeError(f"Cannot verify /proc identity for PID {pid}; observation failure is not proof of exit: {exc}") from exc


def same_process(record: dict) -> dict | None:
    info = proc_info(record.get("pid", -1))
    if info is not None and record.get("start_ticks") is not None and info["start_ticks"] != record["start_ticks"]:
        return None
    return info


def clean_environment() -> dict:
    env = os.environ.copy()
    for key in list(env):
        if key.lower().endswith("_proxy"):
            env.pop(key)
    env["HF_HOME"] = "/home/yzx/doct/artifacts/hf_cache"
    env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def option_value(command: list[str], option: str):
    try:
        return command[command.index(option) + 1]
    except (ValueError, IndexError):
        return None


def verified_server(record: dict) -> dict | None:
    server_template(record, record.get("gpu"))
    info = same_process(record)
    if info is None:
        return None
    command = info["cmdline"]
    is_vllm = any(Path(token).name == "vllm" for token in command) and "serve" in command
    if not is_vllm or MODEL_PATH not in command or option_value(command, "--port") != str(record.get("port")):
        raise RuntimeError(f"Refusing server PID identity mismatch at PID {record.get('pid')}")
    if info["pgid"] != info["pid"]:
        raise RuntimeError(f"Study server PID {info['pid']} does not own an isolated process group")
    if record.get("pgid") is not None and record["pgid"] != info["pgid"]:
        raise RuntimeError(f"Recorded server process group differs for PID {info['pid']}")
    return info


def server_template(record: dict, gpu: int) -> list[str]:
    """Accept a study server template independent of its historical PID."""
    if (not isinstance(gpu, int) or isinstance(gpu, bool) or gpu not in (0, 1, 2)
            or not isinstance(record, dict) or record.get("gpu") != gpu
            or record.get("port") != 8030 + gpu or not isinstance(record.get("pid"), int)
            or isinstance(record.get("pid"), bool) or record["pid"] <= 0):
        raise RuntimeError(f"Invalid study-owned GPU{gpu} server record")
    command = record.get("command")
    if (not isinstance(command, list) or not all(isinstance(token, str) for token in command)
            or not any(Path(token).name == "vllm" for token in command) or "serve" not in command
            or MODEL_PATH not in command or option_value(command, "--port") != str(8030 + gpu)
            or option_value(command, "--served-model-name") != "docmemo-model"
            or option_value(command, "--host") != "127.0.0.1"):
        raise RuntimeError(f"GPU{gpu} server template differs from the study model/port/interface")
    return list(command)


def live_generation_jobs(directory: Path) -> list[dict]:
    """Inspect /proc for this study's runners, including unrecorded survivors."""
    found = []
    directory = directory.resolve()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = [token for token in (entry / "cmdline").read_bytes().decode().split("\0") if token]
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if not any(Path(token).name == "run_t015.py" for token in command):
            continue
        target = Path(option_value(command, "--results-dir") or ROOT / "research/results/T015").resolve()
        if target != directory and directory not in target.parents:
            continue
        info = proc_info(int(entry.name))
        if info is not None:
            found.append(info)
    return found


def require_terminal_recovery(*, enabled: bool, server_live: bool, jobs_live: bool, port_busy: bool) -> None:
    """Pure guard; an observation timeout never qualifies as terminal recovery."""
    if server_live:
        raise RuntimeError("Refusing recovery of a live server; continue observing the same process")
    if not enabled:
        raise RuntimeError("Study server is terminal; explicit --recover-terminal-servers is required to start a replacement")
    if jobs_live:
        raise RuntimeError("Refusing terminal-server recovery while study generation jobs are live")
    if port_busy:
        raise RuntimeError("Refusing terminal-server recovery while the original port is occupied")


def healthy_server(port: int) -> bool:
    try:
        with HTTP.open(Request(f"http://127.0.0.1:{port}/health"), timeout=4) as response:
            return response.status == 200
    except (OSError, HTTPError, URLError):
        return False


def port_in_use(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2):
            return True
    except ConnectionRefusedError:
        return False


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def gate_from_metrics(metrics: dict) -> dict:
    """Use the frozen protocol's percentage-point thresholds, without tuning."""
    if metrics.get("status") != "complete":
        raise ValueError("Gate requires a complete six-arm paired cohort")
    deltas = {}
    for baseline in ("F1", "G1"):
        for group in ("overall", "A"):
            row = metrics["paired_comparisons"][f"O1_minus_{baseline}"][group]
            if row.get("status") != "complete" or row.get("n") != row.get("n_expected") or row.get("delta_pp") is None:
                raise ValueError(f"Incomplete gate comparison O1/{baseline}/{group}")
            deltas[f"O1_minus_{baseline}_{group}_pp"] = row["delta_pp"]
    passed = all(deltas[f"O1_minus_{baseline}_overall_pp"] >= 2.0 - 1e-10
                 and deltas[f"O1_minus_{baseline}_A_pp"] >= -2.0 - 1e-10 for baseline in ("F1", "G1"))
    return {"passed": passed, "deltas": deltas, "rule": {
        "O1_minus_F1_overall_pp_min": 2, "O1_minus_G1_overall_pp_min": 2,
        "O1_minus_F1_A_pp_min": -2, "O1_minus_G1_A_pp_min": -2,
    }, "interpretation": "diagnostic pilot gate, not significance or held-out generalization"}


def expansion_gate(metrics: dict, audit: dict) -> dict:
    performance = gate_from_metrics(metrics)
    quality = {"passed": audit.get("status") == "passed" and audit.get("quality_status") == "passed",
               "structural_status": audit.get("status"), "quality_status": audit.get("quality_status"),
               "failures": audit.get("quality_failures", []), "thresholds": audit.get("thresholds", {})}
    return {"passed": performance["passed"] and quality["passed"],
            "performance_gate": performance, "quality_gate": quality,
            "rule": "extend only when frozen performance thresholds and pilot run-quality thresholds both pass"}


class Driver:
    def __init__(self, args):
        self.args = args
        self.directory = args.results_dir.resolve()
        self.progress_path = self.directory / "progress.json"
        self.state = read_json(self.progress_path, {"jobs": {}, "stages": {}})
        self.state.setdefault("jobs", {})
        self.state.setdefault("stages", {})
        self.children: dict[str, subprocess.Popen] = {}
        self.server_children: dict[int, subprocess.Popen] = {}
        self.servers = read_json(self.directory / "own_servers.json", [])
        self.last_heartbeat = 0.

    def save(self, stage=None, **values):
        self.state.update(values)
        if stage:
            self.state["stage"] = stage
        self.state.update(driver_pid=os.getpid(), updated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        atomic_json(self.progress_path, self.state)

    def event(self, event, **values):
        print(json.dumps(dict(event=event, stage=self.state.get("stage"), **values), ensure_ascii=False), flush=True)

    def heartbeat(self, force=False):
        if not force and time.monotonic() - self.last_heartbeat < 60:
            return
        self.last_heartbeat = time.monotonic()
        live = {key: value["pid"] for key, value in self.state["jobs"].items() if same_process(value)}
        self.save(live_pids=live)
        self.event("heartbeat", live_pids=live, elapsed_seconds=round(time.time() - self.state["started_unix"], 1))

    def configured_server_template(self):
        command = server_template(read_json(self.directory / "server_gpu0.json"), 0)
        command[command.index("--max-model-len") + 1] = str(self.args.server_max_model_len)
        return command

    def freeze(self):
        paths = [ROOT / "src/t015/run_t015.py", ROOT / "src/t015/controllers.py",
                 ROOT / "src/t015/analyze.py", ROOT / "src/t015/drive_study.py",
                 ROOT / "src/t015/validate_smoke.py", ROOT / "scripts/judge_resumable.py",
                 ROOT / "evaluation/evaluate_responses.py", ROOT / "prompts/doc_qa_prompt.txt",
                 ROOT / "research/protocols/T014_T015_protocol.md"]
        paths += sorted((ROOT / "src/t015/prompts").glob("*.txt"))
        samples = read_json(self.args.samples_file)
        summary_dir = Path("/home/yzx/doct/artifacts/mmlb/qwen35_9b/summaries")
        summaries = {doc_id: file_sha(summary_dir / f"{doc_id}.json") for doc_id in sorted({row["doc_id"] for row in samples})}
        server_command = self.configured_server_template()
        frozen = {"scientific_settings": {
            "model": "docmemo-model", "model_path": MODEL_PATH, "seed": 20261016,
            "server_command_template": server_command,
            "server_max_model_len": self.args.server_max_model_len,
            "pilot_n": 240, "full_n": 1091, "page_schedule": [5, 7, 9],
            "qa_tokens": 2048, "controller_tokens": 1500, "consolidation_tokens": 400,
            "thinking": False, "judge": "gpt-6-luna", "judge_base_url": "https://llm-api.net/v1",
            "qa_cache": "/home/yzx/doct/artifacts/t015_common_qa_cache",
            "shared_reader_observations": True,
            "invalid_controller_rate_max": self.args.max_invalid_controller_rate,
            "finish_length_rate_max": self.args.max_finish_length_rate,
            "raw_unvisited_support_event_rate_max": self.args.max_raw_unvisited_support_rate,
            "final_parse_invalid_rate_max": self.args.max_final_parse_invalid_rate,
            "smoke_gate": "hard structural integrity only; stochastic quality rates reported",
            "full_expansion_gate": "frozen performance gate AND pilot quality_status passed",
        }, "source_sha256": {str(path.relative_to(ROOT)): file_sha(path) for path in paths},
                  "samples_sha256": file_sha(self.args.samples_file),
                  "top_pages_sha256": file_sha(ROOT / "data/MMLongBench/query_top_pages/top_pages_k30_full.json"),
                  "summary_sha256": summaries}
        path = self.directory / "study_config.json"
        prior = read_json(path)
        if prior is not None and prior != frozen:
            raise RuntimeError("Frozen source/settings differ from study_config.json; do not mix experimental configurations")
        atomic_json(path, frozen)
        self.state["frozen_config_sha256"] = file_sha(path)
        self.save()

    def wait_smoke(self):
        self.save("waiting_smoke")
        records = read_json(self.args.smoke_dir / "processes.json")
        if not isinstance(records, list) or {row.get("policy") for row in records} != set(POLICIES):
            raise RuntimeError("Smoke processes.json must identify exactly all four policies")
        while True:
            live = []
            for record in records:
                info = same_process(record)
                if info:
                    if (not any("run_t015.py" in token for token in info["cmdline"])
                            or option_value(info["cmdline"], "--policy") != record["policy"]
                            or Path(option_value(info["cmdline"], "--results-dir") or "").resolve() != self.args.smoke_dir.resolve()):
                        raise RuntimeError(f"Smoke PID was reused by another process: {record['pid']}")
                    live.append({"policy": record["policy"], **info})
            self.state["smoke_live"] = live
            self.heartbeat()
            if not live:
                break
            time.sleep(5)
        self.save("audit_smoke", smoke_live=[])
        self.audit(self.args.smoke_dir, 6)
        self.state["stages"]["smoke"] = "passed"
        self.save()

    def audit(self, directory, n):
        result = audit_run(directory, expected_n=n, samples_file=self.args.samples_file,
                           max_invalid_controller_rate=self.args.max_invalid_controller_rate,
                           max_finish_length_rate=self.args.max_finish_length_rate,
                           max_raw_unvisited_support_rate=self.args.max_raw_unvisited_support_rate,
                           max_final_parse_invalid_rate=self.args.max_final_parse_invalid_rate,
                           verify_pdf=n == 6, progress_callback=self.heartbeat)
        atomic_json(directory / "audit.json", result)
        if result["status"] != "passed":
            raise RuntimeError(f"Structural audit failed in {directory}: " + "; ".join(result["failures"][:8]))
        if result["quality_status"] != "passed":
            self.event("quality_warning", results_dir=str(directory), expected_n=n,
                       quality_status=result["quality_status"], quality_failures=result["quality_failures"])
        return result

    def save_servers(self):
        atomic_json(self.directory / "own_servers.json", self.servers)
        self.save(servers=[{k: row.get(k) for k in ("pid", "gpu", "port", "start_ticks", "log_path")}
                           for row in self.servers])

    def register_legacy_server(self):
        """Include the already authorized GPU0 server even if smoke audit fails."""
        legacy = read_json(self.directory / "server_gpu0.json")
        server_template(legacy, 0)
        known = next((row for row in self.servers if row.get("pid") == legacy["pid"] and row.get("port") == 8030), None)
        # Prefer the already captured start time to detect PID reuse, including
        # when the legacy record predates start-time bookkeeping.
        info = verified_server(known or legacy)
        if known is None:
            self.servers.append(dict(legacy,
                start_ticks=info["start_ticks"] if info else legacy.get("start_ticks"),
                pgid=info["pgid"] if info else legacy.get("pgid", legacy["pid"]),
                ownership="adopted study-owned server_gpu0.json", log_path=str(self.directory / "logs/server_gpu0.log")))
            self.save_servers()

    def ensure_servers(self):
        self.save("servers")
        legacy = read_json(self.directory / "server_gpu0.json")
        template = self.configured_server_template()
        self.register_legacy_server()
        active = []
        for row in self.servers:
            if row.get("gpu") in self.args.gpus:
                info = verified_server(row)
                if info:
                    if option_value(info["cmdline"], "--max-model-len") != str(self.args.server_max_model_len):
                        raise RuntimeError("Live study server context differs from the requested frozen capacity; do not replace a live server")
                    active.append(row)
        if len({row["gpu"] for row in active}) != len(active):
            raise RuntimeError("Multiple live study-server records claim the same GPU; inspect ownership before continuing")
        free = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True)
        free_mb = {int(parts[0]): int(parts[1]) for line in free.stdout.splitlines() if line.strip()
                   for parts in [line.split(",")]}
        for gpu in self.args.gpus:
            if any(row["gpu"] == gpu for row in active):
                continue
            history = [row for row in self.servers if row.get("gpu") == gpu]
            port = 8030 + gpu
            if history:
                require_terminal_recovery(enabled=self.args.recover_terminal_servers,
                    server_live=any(verified_server(row) is not None for row in history),
                    jobs_live=bool(live_generation_jobs(self.directory)), port_busy=port_in_use(port))
            elif port_in_use(port):
                raise RuntimeError(f"Port {port} is already served by an unrecorded process; refusing adoption")
            if free_mb.get(gpu, 0) <= 38 * 1024:
                if gpu == 0:
                    raise RuntimeError("Terminal GPU0 recovery requires >38GiB free; inspect surviving processes without terminating unrelated jobs")
                self.event("gpu_skipped", gpu=gpu, free_mb=free_mb.get(gpu), reason="requires >38GiB free")
                continue
            command = list(template)
            command[command.index("--port") + 1] = str(port)
            environment = clean_environment()
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
            log_path = self.directory / f"logs/server_gpu{gpu}.log"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a") as log:
                child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
            self.server_children[child.pid] = child
            info = proc_info(child.pid)
            row = dict(pid=child.pid, gpu=gpu, port=port, command=command, ownership="spawned by T015 drive_study",
                       start_ticks=info["start_ticks"] if info else None, pgid=child.pid, log_path=str(log_path))
            if history:
                row.update(recovery="explicit --recover-terminal-servers", recovered_from_pids=[old["pid"] for old in history],
                           recovered_unix=time.time())
            self.servers.append(row)
            active.append(row)
            atomic_json(self.directory / f"server_gpu{gpu}.json", row)
            self.save_servers()
            self.event("server_started", gpu=gpu, pid=child.pid, port=port, log_path=str(log_path))
        # Server startup may take minutes. There is deliberately no timeout
        # that restarts or duplicates a still-live loading process.
        while True:
            pending = []
            for row in active:
                if not verified_server(row):
                    raise RuntimeError(f"Study server exited before readiness: GPU {row['gpu']}; see {row.get('log_path')}")
                if not healthy_server(row["port"]):
                    pending.append(row["pid"])
            if not pending:
                break
            self.state["loading_server_pids"] = pending
            self.heartbeat()
            time.sleep(5)
        urls = [f"http://127.0.0.1:{row['port']}/v1" for row in sorted(active, key=lambda row: row["gpu"])]
        self.save(healthy_base_urls=urls, loading_server_pids=[])
        return urls

    def output_complete(self, directory: Path, policy: str, expected_n: int) -> bool:
        manifest = read_json(directory / "manifest.json")
        if manifest is None:
            return False
        if manifest.get("n_samples") != expected_n:
            raise RuntimeError(f"Wrong population in {directory}/manifest.json")
        expected = set(manifest["selected_sample_ids"])
        if len(expected) != expected_n:
            raise RuntimeError("Manifest sample IDs/count invalid")
        for name in (f"{policy}_traces", *(f"{arm}_predictions" for arm in ARMS[policy])):
            path = directory / f"{name}.jsonl"
            if not path.exists():
                return False
            rows = unique_rows(read_rows(path), str(path))
            if not set(rows).issubset(expected):
                raise RuntimeError(f"Unexpected sample IDs in {path}")
            if any(row.get("error") or row.get("calls_incomplete") for row in rows.values()):
                raise RuntimeError(f"Pipeline errors in {path}; repair before continuing, do not reinterpret as method failures")
            if set(rows) != expected:
                return False
        return True

    def generation_live(self, stage: str) -> bool:
        return any(same_process(self.state["jobs"].get(f"{stage}/{policy}", {})) for policy in POLICIES)

    def run_jobs(self, specifications: list[dict], complete):
        """Run/adopt independent jobs, waiting for all before reporting failure."""
        errors = []
        pending = {}
        for spec in specifications:
            key, command = spec["key"], spec["command"]
            old = self.state["jobs"].get(key)
            info = same_process(old) if old else None
            if info:
                if old.get("command") != command or not any(token in info["cmdline"] for token in command if token.endswith(".py")):
                    raise RuntimeError(f"Live job {key} does not match requested command; refusing duplicate/replacement")
                pending[key] = spec
                self.event("job_adopted", key=key, pid=old["pid"], log_path=old["log_path"])
                continue
            if complete(spec):
                self.event("job_already_complete", key=key)
                continue
            log_path = Path(spec["log_path"])
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with log_path.open("a") as log:
                log.write(json.dumps({"event": "driver_launch", "command": command}) + "\n")
                log.flush()
                child = subprocess.Popen(command, cwd=ROOT, env=clean_environment(), stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            info = proc_info(child.pid)
            self.children[key] = child
            self.state["jobs"][key] = dict(command=command, pid=child.pid, pgid=child.pid,
                start_ticks=info["start_ticks"] if info else None, log_path=str(log_path), status="running",
                launched_unix=time.time(), previous_attempts=old.get("previous_attempts", 0) + 1 if old else 1)
            pending[key] = spec
            self.save()
            self.event("job_started", key=key, pid=child.pid, log_path=str(log_path))
        while pending:
            for key, spec in list(pending.items()):
                record = self.state["jobs"][key]
                child = self.children.get(key)
                code = child.poll() if child is not None else None
                if same_process(record) and (child is None or code is None):
                    continue
                if child is not None:
                    code = child.wait()
                record.update(status="terminal", returncode=code, ended_unix=time.time())
                self.save()
                if code not in (None, 0):
                    errors.append(f"{key} exit={code}; see {record['log_path']}")
                else:
                    try:
                        if not complete(spec):
                            errors.append(f"{key} terminal but output incomplete; see {record['log_path']}")
                    except (OSError, ValueError, RuntimeError) as exc:
                        errors.append(f"{key}: {exc}")
                pending.pop(key)
                self.event("job_terminal", key=key, returncode=code)
            self.heartbeat()
            if pending:
                time.sleep(5)
        if errors:
            raise RuntimeError("; ".join(errors))

    def generate(self, directory: Path, n: int, urls: list[str], stage: str):
        self.freeze()
        self.save(f"{stage}_generation")
        directory.mkdir(parents=True, exist_ok=True)
        specifications = []
        for policy in POLICIES:
            command = [str(self.args.python), "-u", "src/t015/run_t015.py", "--policy", policy,
                       "--results-dir", str(directory), "--n-samples", str(n), "--workers", "12",
                       "--seed", "20261016", "--qa-tokens", "2048", "--control-tokens", "1500",
                       "--samples", str(self.args.samples_file), "--base-urls", *urls]
            specifications.append(dict(key=f"{stage}/{policy}", command=command, policy=policy,
                                       log_path=str(directory / f"logs/{policy}.log")))
        self.run_jobs(specifications, lambda spec: self.output_complete(directory, spec["policy"], n))
        self.save(f"{stage}_audit")
        self.audit(directory, n)
        self.state["stages"][f"{stage}_generation"] = "passed"
        self.save()

    def judge_complete(self, directory: Path, arm: str, n: int) -> bool:
        predictions = unique_rows(read_rows(directory / f"{arm}_predictions.jsonl"), f"{arm} predictions")
        output = directory / f"{arm}_eval_gpt6luna.jsonl"
        if not output.exists():
            return False
        rows = unique_rows(read_rows(output), str(output))
        if not set(rows).issubset(predictions):
            raise RuntimeError(f"Stale/foreign judge IDs in {output}")
        for sid, row in rows.items():
            if row.get("score") not in (0, 1) or row.get("error") or row.get("judge_model") != "gpt-6-luna":
                raise RuntimeError(f"Unresolved judge error in {output}/{sid}; repair before further inference")
            if row.get("predicted_answer") != predictions[sid].get("final_answer"):
                raise RuntimeError(f"Stale judged prediction in {output}/{sid}")
        if len(rows) != n or set(rows) != set(predictions):
            return False
        meta = read_json(output.with_suffix(".meta.json"))
        if not meta:
            return False
        if meta.get("input_sha256") != file_sha(directory / f"{arm}_predictions.jsonl") or meta.get("unresolved_judge_errors") != 0:
            raise RuntimeError(f"Judge metadata mismatch/errors in {output}")
        return meta.get("completed") == n and meta.get("total") == n

    def evaluate(self, directory: Path, n: int, stage: str):
        self.save(f"{stage}_judging")
        reuse = list(self.args.reuse)
        if stage == "full":
            reuse += [self.directory / f"{arm}_eval_gpt6luna.jsonl" for arm in ALL_ARMS]
        # Serial arms deliberately allow later arms to reuse exact earlier
        # answers. Each arm's judge itself uses bounded concurrent API calls.
        for arm in ALL_ARMS:
            command = [str(self.args.python), "-u", "scripts/judge_resumable.py",
                       "--input", str(directory / f"{arm}_predictions.jsonl"),
                       "--output", str(directory / f"{arm}_eval_gpt6luna.jsonl"),
                       "--key-file", str(self.args.key_file), "--ground-truth", str(self.args.samples_file),
                       "--base-url", "https://llm-api.net/v1", "--model", "gpt-6-luna",
                       "--workers", str(self.args.judge_workers)]
            existing_reuse = list(dict.fromkeys(str(path) for path in reuse if Path(path).exists()))
            if existing_reuse:
                command += ["--reuse", *existing_reuse]
            spec = dict(key=f"{stage}/judge_{arm}", arm=arm, command=command,
                        log_path=str(directory / f"logs/judge_{arm}.log"))
            self.run_jobs([spec], lambda item: self.judge_complete(directory, item["arm"], n))
            reuse.append(directory / f"{arm}_eval_gpt6luna.jsonl")
        self.save(f"{stage}_analysis")
        command = [str(self.args.python), "-u", "src/t015/analyze.py", "--results-dir", str(directory),
                   "--samples-file", str(self.args.samples_file), "--expected-n", str(n)]
        metrics_path = directory / "metrics.json"
        def analysis_complete(_):
            if not metrics_path.exists():
                return False
            metrics = read_json(metrics_path)
            if metrics.get("status") != "complete" or metrics.get("coverage", {}).get("expected_n") != n:
                return False
            # Analysis must postdate every prediction, evaluation, and manifest.
            sources = [directory / "manifest.json"] + [directory / f"{arm}_{kind}.jsonl"
                       for arm in ALL_ARMS for kind in ("predictions", "eval_gpt6luna")]
            return metrics_path.stat().st_mtime_ns >= max(path.stat().st_mtime_ns for path in sources)
        self.run_jobs([dict(key=f"{stage}/analyze", command=command,
                           log_path=str(directory / "logs/analyze.log"))], analysis_complete)
        self.state["stages"][f"{stage}_evaluation"] = "passed"
        self.save()
        return read_json(metrics_path)

    def cleanup_servers(self):
        """Stop only verified study-owned isolated server process groups."""
        self.save("cleanup_servers")
        failures = []
        for record in self.servers:
            try:
                info = verified_server(record)
                if not info:
                    continue
                # Check identity immediately before killpg; never rely on a
                # file's PID alone, especially on a resumed driver.
                os.killpg(info["pgid"], signal.SIGTERM)
                record["shutdown_signal"] = "SIGTERM"
                record["shutdown_unix"] = time.time()
                self.event("server_stopping", pid=info["pid"], gpu=record["gpu"], port=record["port"])
            except (OSError, RuntimeError) as exc:
                failures.append(str(exc))
        deadline = time.monotonic() + 45
        while time.monotonic() < deadline and any(same_process(row) for row in self.servers):
            self.heartbeat()
            time.sleep(2)
        for record in self.servers:
            try:
                info = verified_server(record)
                if info:
                    os.killpg(info["pgid"], signal.SIGKILL)
                    record["shutdown_signal"] = "SIGKILL"
                child = self.server_children.get(record["pid"])
                if child is not None:
                    child.poll()
            except (OSError, RuntimeError) as exc:
                failures.append(str(exc))
        self.save_servers()
        if failures:
            self.state["cleanup_failures"] = failures
            self.save()
            self.event("cleanup_refused_or_failed", reasons=failures)
        return failures

    def run(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        self.state.setdefault("started_unix", time.time())
        previous = {key: self.state[key] for key in ("driver_pid", "stage", "outcome", "error", "updated_at", "cleanup_failures")
                    if key in self.state}
        if previous:
            self.state.setdefault("attempt_history", []).append(previous)
        for key in ("error", "cleanup_failures"):
            self.state.pop(key, None)
        self.save("initializing", outcome="running", attempt_started_unix=time.time())
        success = False
        try:
            self.register_legacy_server()
            self.freeze()
            self.wait_smoke()
            urls = None
            if not self.generation_live("pilot") and all(self.output_complete(self.directory, policy, 240) for policy in POLICIES):
                self.audit(self.directory, 240)
            else:
                urls = self.ensure_servers()
                self.generate(self.directory, 240, urls, "pilot")
            metrics = self.evaluate(self.directory, 240, "pilot")
            pilot_audit = read_json(self.directory / "audit.json")
            gate = expansion_gate(metrics, pilot_audit)
            atomic_json(self.directory / "gate.json", dict(gate, metrics_sha256=file_sha(self.directory / "metrics.json"),
                        pilot_audit_sha256=file_sha(self.directory / "audit.json")))
            self.save("pilot_gate", gate=gate)
            self.event("pilot_gate", **gate)
            if gate["passed"]:
                full = self.directory / "full"
                if not self.generation_live("full") and all(self.output_complete(full, policy, 1091) for policy in POLICIES):
                    self.audit(full, 1091)
                else:
                    if urls is None:
                        urls = self.ensure_servers()
                    self.generate(full, 1091, urls, "full")
                self.evaluate(full, 1091, "full")
                self.state["outcome"] = "full_completed"
            else:
                self.state["outcome"] = "pilot_completed_gate_not_met"
            success = True
        except BaseException as exc:
            self.state.update(outcome="stopped_requires_review", error=f"{type(exc).__name__}: {exc}")
            self.save("failed")
            self.event("study_stopped", error=self.state["error"])
            raise
        finally:
            cleanup_failures = self.cleanup_servers()
            self.save("complete" if success and not cleanup_failures else "failed")
            if success and cleanup_failures:
                raise RuntimeError("Study outputs complete but server cleanup failed; see progress.json cleanup_failures")


def self_test():
    assert proc_info(os.getpid())["pid"] == os.getpid()
    assert proc_info(999999999) is None
    assert same_process({"pid": os.getpid(), "start_ticks": -1}) is None
    fixture = {"status": "complete", "paired_comparisons": {}}
    for baseline in ("F1", "G1"):
        fixture["paired_comparisons"][f"O1_minus_{baseline}"] = {
            group: {"status": "complete", "n": 240, "n_expected": 240, "delta_pp": delta}
            for group, delta in (("overall", 2.), ("A", -2.))}
    assert gate_from_metrics(fixture)["passed"]
    quality = {"status": "passed", "quality_status": "passed", "quality_failures": [], "thresholds": {}}
    assert expansion_gate(fixture, quality)["passed"]
    quality["quality_status"] = "failed"
    assert not expansion_gate(fixture, quality)["passed"]
    quality["quality_status"] = "passed"
    quality["status"] = "failed"
    assert not expansion_gate(fixture, quality)["passed"]
    quality["status"] = "passed"
    fixture["paired_comparisons"]["O1_minus_G1"]["A"]["delta_pp"] = -2.01
    assert not gate_from_metrics(fixture)["passed"]
    assert not expansion_gate(fixture, quality)["passed"]
    fixture["status"] = "partial"
    try:
        gate_from_metrics(fixture)
    except ValueError:
        pass
    else:
        raise AssertionError("Partial metrics must never pass the expansion gate")
    from src.t015.validate_smoke import schema_valid
    assert not schema_valid({"action": "answer"})
    require_terminal_recovery(enabled=True, server_live=False, jobs_live=False, port_busy=False)
    for invalid in (dict(enabled=False, server_live=False, jobs_live=False, port_busy=False),
                    dict(enabled=True, server_live=True, jobs_live=False, port_busy=False),
                    dict(enabled=True, server_live=False, jobs_live=True, port_busy=False),
                    dict(enabled=True, server_live=False, jobs_live=False, port_busy=True)):
        try:
            require_terminal_recovery(**invalid)
        except RuntimeError:
            pass
        else:
            raise AssertionError(f"Unsafe server recovery was allowed: {invalid}")
    template = {"pid": 999999999, "gpu": 0, "port": 8030,
                "command": ["/env/bin/vllm", "serve", MODEL_PATH, "--served-model-name", "docmemo-model",
                            "--host", "127.0.0.1", "--port", "8030"]}
    assert server_template(template, 0) == template["command"]
    assert verified_server(template) is None
    bad = dict(template, port=8031)
    try:
        server_template(bad, 0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("Wrong server port must be rejected")
    print("T015 driver no-model self-tests passed.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "research/results/T015")
    parser.add_argument("--smoke-dir", type=Path, default=ROOT / "research/results/T015/smoke")
    parser.add_argument("--gpus", default="0,1,2", help="0 or 0,1,2; live servers are always reused")
    parser.add_argument("--recover-terminal-servers", action="store_true",
                        help="Explicitly replace terminal study servers only when their ports and study generation jobs are idle")
    parser.add_argument("--server-max-model-len", type=int, default=65536,
                        help="Uniform serving capacity; fixed in study_config.json, without changing reader output budgets")
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON)
    parser.add_argument("--samples-file", type=Path, default=ROOT / "data/MMLongBench/samples.json")
    parser.add_argument("--key-file", type=Path, default=Path("/home/yzx/doct/artifacts/secrets/gpt6luna_key"))
    parser.add_argument("--judge-workers", type=int, default=48)
    parser.add_argument("--reuse", type=Path, nargs="*", default=[])
    parser.add_argument("--max-invalid-controller-rate", type=float, default=.05)
    parser.add_argument("--max-finish-length-rate", type=float, default=.05)
    parser.add_argument("--max-raw-unvisited-support-rate", type=float, default=.10)
    parser.add_argument("--max-final-parse-invalid-rate", type=float, default=.05)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    try:
        args.gpus = [int(value) for value in args.gpus.split(",")]
    except ValueError:
        parser.error("--gpus must be 0 or 0,1,2")
    if args.gpus not in ([0], [0, 1, 2]):
        parser.error("--gpus must be 0 or 0,1,2")
    if not 2048 <= args.server_max_model_len <= 262144:
        parser.error("--server-max-model-len must fit the frozen backbone's native 262144-token context")
    if not (0 <= args.max_invalid_controller_rate <= 1 and 0 <= args.max_finish_length_rate <= 1
            and 0 <= args.max_raw_unvisited_support_rate <= 1 and 0 <= args.max_final_parse_invalid_rate <= 1):
        parser.error("Audit rate thresholds must be between 0 and 1")
    args.results_dir.mkdir(parents=True, exist_ok=True)
    with (args.results_dir / "driver.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "Another study driver holds driver.lock; observe it instead of starting a duplicate.\n")
        Driver(args).run()


if __name__ == "__main__":
    main()
