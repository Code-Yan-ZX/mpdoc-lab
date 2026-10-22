"""Own T028's single GPU2 service; default status never starts a process.

Only the recorded wrapper receives stop signals.  Its unreaped direct child
owns the isolated vLLM process group until all cleanup has finished.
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
import time

from src.t018.runtime import proc

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T028"
RECORD = OUT / "server.json"
GPU = 2
PORT = 8050
LIMIT = 2 * 60 * 60


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def history():
    path = OUT / "server_sessions.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def load_record():
    return json.loads(RECORD.read_text()) if RECORD.exists() else None


def live(record):
    return bool(record and proc(record.get("wrapper_pid", -1)) == record.get("wrapper_identity")
                and proc(record.get("pid", -1)) == record.get("child_identity"))


def stop():
    record = load_record()
    if not record:
        return {"state": "absent", "live": False}
    identity = proc(record["wrapper_pid"])
    if identity is None:
        if proc(record["pid"]) == record.get("child_identity"):
            raise RuntimeError("Owned child exists without its wrapper; inspect ownership manually")
        return {"state": record.get("state"), "live": False}
    if identity != record["wrapper_identity"]:
        raise RuntimeError("Wrapper PID identity changed; refuse signal")
    os.kill(record["wrapper_pid"], signal.SIGTERM)
    return {"state": "stop_requested", "wrapper_pid": record["wrapper_pid"]}


def generation_complete(plan_sha256):
    """An explicit, hash-bound driver signal releases the service immediately."""
    path = OUT / "generation_complete.json"
    if not path.exists():
        return False
    try:
        value = json.loads(path.read_text())
        return value.get("completed") is True and value.get("plan_sha256") == plan_sha256
    except (OSError, ValueError):
        return False


def child_exited_without_reaping(pid):
    return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def group_members(pgid):
    found = []
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            identity = proc(int(path.name))
            if identity and identity["pgid"] == pgid:
                found.append({"pid": int(path.name), **identity})
    return found


def release_child(child):
    # The direct child has not been reaped, so its PID/process-group id cannot
    # be reused during either graceful cleanup or the forced cleanup deadline.
    for sig, grace in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + grace
        while time.monotonic() < deadline:
            if not group_members(child.pid):
                break
            time.sleep(.25)
        if not group_members(child.pid):
            break
    residual = group_members(child.pid)
    if residual:
        raise RuntimeError("Owned process group failed to release: " + json.dumps(residual))
    return child.wait(timeout=10)


def serve():
    OUT.mkdir(parents=True, exist_ok=True)
    prior = load_record()
    if prior and proc(prior.get("wrapper_pid", -1)) == prior.get("wrapper_identity"):
        raise RuntimeError("Prior T028 wrapper remains live")
    if prior and proc(prior.get("pid", -1)) == prior.get("child_identity"):
        raise RuntimeError("Prior owned child remains live without wrapper")
    plan_path = OUT / "plan.json"
    freeze_path = OUT / "freeze.json"
    plan_hash = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    freeze = json.loads(freeze_path.read_text())
    if freeze.get("plan_sha256") != plan_hash:
        raise RuntimeError("Plan must be independently frozen before GPU startup")
    plan = json.loads(plan_path.read_text())
    endpoint = plan.get("config", {}).get("endpoint", plan.get("endpoint"))
    if endpoint is not None and endpoint.rstrip("/") != f"http://127.0.0.1:{PORT}/v1":
        raise RuntimeError("Frozen endpoint differs from this owned service")
    if generation_complete(plan_hash):
        raise RuntimeError("The frozen generation plan is already complete")
    used = sum(value["occupied_seconds"] for value in history())
    remaining = LIMIT - used
    if remaining <= 0:
        raise RuntimeError("Cumulative two-hour GPU limit exhausted")
    state = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True)
    selected = next([int(value.strip()) for value in line.split(",")]
                    for line in state.splitlines() if int(line.split(",")[0]) == GPU)
    if selected[1] >= 1000 or selected[2] >= 5:
        raise RuntimeError("GPU2 is occupied; no other process will be touched")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", PORT))
    source = ROOT / "research/results/T021/server.json"
    original = json.loads(source.read_text())
    command = list(original["command"])
    if command[command.index("--port") + 1] != "8044":
        raise RuntimeError("Unexpected original T021 port")
    if command[command.index("--max-model-len") + 1] != "131072":
        raise RuntimeError("Unexpected original T021 context")
    if command[command.index("--served-model-name") + 1] != "docmemo-model":
        raise RuntimeError("Unexpected original model alias")
    command[command.index("--port") + 1] = str(PORT)
    environment = os.environ.copy()
    for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        environment.pop(key, None)
    environment.update(CUDA_VISIBLE_DEVICES=str(GPU), VLLM_USE_FLASHINFER_SAMPLER="0")
    requested = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: requested.append(signum))
    started = time.time()
    monotonic_start = time.monotonic()
    (OUT / "logs").mkdir(exist_ok=True)
    with (OUT / "logs/server.log").open("a") as log:
        child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    record = None
    reason = "server_exit"
    try:
        identity = proc(child.pid)
        if not identity or identity["command"] != command or identity["pgid"] != child.pid:
            raise RuntimeError("Launched service identity unavailable or unexpected")
        record = dict(pid=child.pid, **identity, child_identity=identity,
                      wrapper_pid=os.getpid(), wrapper_identity=proc(os.getpid()),
                      gpu=GPU, port=PORT, launched_unix=started, gpu_before=state,
                      state="running", plan_sha256=plan_hash,
                      remaining_seconds_at_launch=remaining, context=131072,
                      max_tokens=16384, native_thinking=False,
                      command_source=str(source.relative_to(ROOT)),
                      command_source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                      command_change="Only --port changes; request-side thinking/token caps belong to frozen driver")
        save(RECORD, record)
        print(json.dumps(record), flush=True)
        while not child_exited_without_reaping(child.pid):
            if requested:
                reason = "requested_stop"
                break
            if time.monotonic() - monotonic_start >= remaining:
                reason = "two_hour_cumulative_limit"
                break
            if generation_complete(plan_hash):
                reason = "frozen_generation_plan_completed"
                break
            time.sleep(.5)
    finally:
        exit_code = release_child(child)
        stopped = time.time()
        record = record or dict(pid=child.pid, wrapper_pid=os.getpid(), gpu=GPU, port=PORT,
                                launched_unix=started, plan_sha256=plan_hash)
        record.update(state="released", stopped_unix=stopped,
                      occupied_seconds=time.monotonic() - monotonic_start,
                      exit_code=exit_code, reason=reason, residual_group_members=[])
        save(RECORD, record)
        with (OUT / "server_sessions.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        save(OUT / "runtime_completion.json", {
            "live": False, "session": record,
            "cumulative_seconds": used + record["occupied_seconds"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="status",
                        choices=("start", "serve", "stop", "status"))
    args = parser.parse_args()
    if args.action in ("start", "serve"):
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / "runtime.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            serve()
    elif args.action == "stop":
        print(json.dumps(stop()))
    else:
        record = load_record()
        print(json.dumps({"record": record, "live": live(record),
                          "completed_seconds": sum(value["occupied_seconds"] for value in history()),
                          "gpu": GPU, "port": PORT, "hard_limit_seconds": LIMIT}))


if __name__ == "__main__":
    main()
