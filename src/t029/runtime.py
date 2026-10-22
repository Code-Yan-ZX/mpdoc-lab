"""Own T029's isolated GPU1/8051 and GPU2/8052 vLLM services.

The default action is read-only status. Start one independently supervised
service with ``start --gpu 1`` or ``start --gpu 2`` only after the plan/source
freeze exists. Each service enforces its own frozen cumulative occupancy limit
and releases its unreaped child's process group on completion, timeout or stop.
Only recorded wrappers receive external stop signals; unrelated jobs are never
searched for or signalled.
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
import uuid

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T029"
GPU_PORTS = {1: 8051, 2: 8052}
SOURCE_COMMAND = ROOT / "research/results/T021/server.json"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    with temporary.open("x") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def proc(pid):
    try:
        path = Path(f"/proc/{int(pid)}")
        fields = (path / "stat").read_text().rsplit(")", 1)[1].split()
        if fields[0] == "Z":
            return None
        return dict(start_ticks=int(fields[19]), pgid=os.getpgid(pid),
                    command=(path / "cmdline").read_bytes().decode().split("\0")[:-1])
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def record_path(gpu):
    return OUT / f"server_gpu{gpu}.json"


def history(gpu):
    path = OUT / f"server_sessions_gpu{gpu}.jsonl"
    if not path.exists():
        return []
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        raise RuntimeError(f"Unsettled runtime history: {path}")
    return [json.loads(line) for line in data.decode().splitlines() if line.strip()]


def load_record(gpu):
    path = record_path(gpu)
    return json.loads(path.read_text()) if path.exists() else None


def live(record):
    return bool(record and proc(record.get("wrapper_pid", -1)) == record.get("wrapper_identity")
                and proc(record.get("pid", -1)) == record.get("child_identity"))


def frozen_configuration(gpu):
    plan_path, freeze_path = OUT / "plan.json", OUT / "freeze.json"
    plan, freeze = json.loads(plan_path.read_text()), json.loads(freeze_path.read_text())
    plan_hash = sha(plan_path)
    if freeze.get("plan_sha256") != plan_hash:
        raise RuntimeError("An independently frozen plan is required before GPU startup")
    bound = {}
    for namespace in ("sources", "source_sha256", "resources"):
        value = freeze.get(namespace, {})
        pairs = value.items() if isinstance(value, dict) else ((row["path"], row["sha256"]) for row in value)
        for path, expected in pairs:
            resolved = Path(path)
            resolved = resolved if resolved.is_absolute() else ROOT / resolved
            bound[str(resolved.resolve())] = expected.get("sha256") if isinstance(expected, dict) else expected
    for required in (Path(__file__).resolve(), SOURCE_COMMAND):
        expected = bound.get(str(required.resolve()))
        if not expected or sha(required) != expected:
            raise RuntimeError(f"Runtime executable/command source is not frozen or changed: {required}")
    config = plan["config"]
    endpoints = config["endpoints_by_gpu"]
    required_endpoints = {str(card): f"http://127.0.0.1:{port}/v1" for card, port in GPU_PORTS.items()}
    if {str(card): value.rstrip("/") for card, value in endpoints.items()} != required_endpoints:
        raise RuntimeError("Frozen dual-card endpoints differ from GPU1/8051 and GPU2/8052")
    limits = config.get("single_gpu_seconds_by_gpu")
    limit = limits[str(gpu)] if limits is not None else config.get("single_gpu_seconds")
    if type(limit) is not int or limit <= 0:
        raise RuntimeError("A positive frozen per-card cumulative occupancy limit is required")
    if config.get("model", "docmemo-model") != "docmemo-model" or config.get("context", 131072) != 131072:
        raise RuntimeError("Frozen model alias/context differs from the original server")
    return plan, plan_hash, limit


def generation_complete(plan_hash, gpu):
    for name, per_gpu in (("generation_complete.json", False),
                          (f"generation_complete_gpu{gpu}.json", True)):
        path = OUT / name
        if not path.exists():
            continue
        try:
            value = json.loads(path.read_text())
            if (value.get("completed") is True and value.get("plan_sha256") == plan_hash
                    and (not per_gpu or value.get("gpu") == gpu)):
                return True
        except (OSError, ValueError):
            continue
    return False


def generation_aborted(plan_hash):
    path = OUT / "generation_abort.json"
    if not path.exists():
        return False
    try:
        value = json.loads(path.read_text())
        return value.get("aborted") is True and value.get("plan_sha256") == plan_hash
    except (OSError, ValueError):
        return False


def stop(gpu):
    record = load_record(gpu)
    if not record:
        return dict(gpu=gpu, state="absent", live=False)
    identity = proc(record["wrapper_pid"])
    if identity is None:
        if proc(record["pid"]) == record.get("child_identity"):
            raise RuntimeError(f"GPU{gpu} child survives without its wrapper; inspect ownership")
        return dict(gpu=gpu, state=record.get("state"), live=False)
    if identity != record["wrapper_identity"]:
        raise RuntimeError(f"GPU{gpu} wrapper PID identity changed; refuse signal")
    os.kill(record["wrapper_pid"], signal.SIGTERM)
    return dict(gpu=gpu, state="stop_requested", wrapper_pid=record["wrapper_pid"])


def child_exited_without_reaping(pid):
    return os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None


def group_members(pgid):
    members = []
    for path in Path("/proc").iterdir():
        if path.name.isdigit():
            identity = proc(int(path.name))
            if identity and identity["pgid"] == pgid:
                members.append(dict(pid=int(path.name), **identity))
    return members


def release_child(child):
    # Keep the direct child unreaped until its complete process group is gone,
    # so neither the process-group id nor PID can be reused during cleanup.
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
        raise RuntimeError("Owned vLLM process group failed to release: " + json.dumps(residual))
    return child.wait(timeout=10)


def status(gpu):
    record = load_record(gpu)
    used = sum(value["occupied_seconds"] for value in history(gpu))
    return dict(gpu=gpu, port=GPU_PORTS[gpu], endpoint=f"http://127.0.0.1:{GPU_PORTS[gpu]}/v1",
                record=record, live=live(record), completed_seconds=used,
                active_elapsed_seconds=(time.time() - record["launched_unix"]) if live(record) else 0)


def write_aggregate_completion():
    with (OUT / ".runtime_summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        services = {str(gpu): status(gpu) for gpu in GPU_PORTS}
        save(OUT / "runtime_completion.json", dict(
            live=any(value["live"] for value in services.values()), services=services,
            cumulative_gpu_seconds=sum(value["completed_seconds"] for value in services.values())))


def serve(gpu):
    port = GPU_PORTS[gpu]
    OUT.mkdir(parents=True, exist_ok=True)
    prior = load_record(gpu)
    if prior and proc(prior.get("wrapper_pid", -1)) == prior.get("wrapper_identity"):
        raise RuntimeError(f"Prior GPU{gpu} wrapper remains live")
    if prior and proc(prior.get("pid", -1)) == prior.get("child_identity"):
        raise RuntimeError(f"Prior GPU{gpu} child remains live without its wrapper")
    if prior and prior.get("state") != "released":
        raise RuntimeError(f"Prior GPU{gpu} runtime accounting is unsettled; inspect before restart")
    plan, plan_hash, limit = frozen_configuration(gpu)
    if generation_complete(plan_hash, gpu):
        raise RuntimeError(f"GPU{gpu} frozen generation plan is already complete")
    if generation_aborted(plan_hash):
        raise RuntimeError("The frozen generation driver aborted; inspect before restarting services")
    used = sum(value["occupied_seconds"] for value in history(gpu))
    remaining = limit - used
    if remaining <= 0:
        raise RuntimeError(f"GPU{gpu} cumulative frozen occupancy limit exhausted")
    state = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], text=True)
    selected = next([int(value.strip()) for value in line.split(",")]
                    for line in state.splitlines() if int(line.split(",")[0]) == gpu)
    if selected[1] >= 1000 or selected[2] >= 5:
        raise RuntimeError(f"GPU{gpu} is occupied; no other process will be touched")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", port))
    command = list(json.loads(SOURCE_COMMAND.read_text())["command"])
    checks = (("--port", "8044"), ("--max-model-len", "131072"), ("--served-model-name", "docmemo-model"))
    for flag, expected in checks:
        if command[command.index(flag) + 1] != expected:
            raise RuntimeError(f"Original T021 server command changed at {flag}")
    command[command.index("--port") + 1] = str(port)
    environment = os.environ.copy()
    for key in ("http_proxy", "https_proxy", "all_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):
        environment.pop(key, None)
    environment.update(CUDA_VISIBLE_DEVICES=str(gpu), VLLM_USE_FLASHINFER_SAMPLER="0")
    requested = []
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda signum, frame: requested.append(signum))
    started, monotonic_start = time.time(), time.monotonic()
    (OUT / "logs").mkdir(exist_ok=True)
    with (OUT / f"logs/server_gpu{gpu}.log").open("a") as log:
        child = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=log,
                                 stderr=subprocess.STDOUT, start_new_session=True)
    record = None
    reason = "server_exit"
    try:
        identity = proc(child.pid)
        if not identity or identity["command"] != command or identity["pgid"] != child.pid:
            raise RuntimeError("Launched service identity unavailable or unexpected")
        record = dict(pid=child.pid, child_identity=identity, wrapper_pid=os.getpid(),
                      wrapper_identity=proc(os.getpid()), gpu=gpu, port=port,
                      endpoint=f"http://127.0.0.1:{port}/v1", launched_unix=started,
                      gpu_before=state, state="running", plan_sha256=plan_hash,
                      cumulative_limit_seconds=limit, remaining_seconds_at_launch=remaining,
                      context=131072, max_tokens=plan["config"].get("max_tokens", 16384),
                      native_thinking=False, CUDA_VISIBLE_DEVICES=str(gpu), command=command,
                      command_source=str(SOURCE_COMMAND.relative_to(ROOT)),
                      command_source_sha256=sha(SOURCE_COMMAND),
                      command_change="Only --port; CUDA_VISIBLE_DEVICES selects isolated physical card")
        save(record_path(gpu), record)
        print(json.dumps(record), flush=True)
        while not child_exited_without_reaping(child.pid):
            if requested:
                reason = "requested_stop"
                break
            if time.monotonic() - monotonic_start >= remaining:
                reason = "frozen_cumulative_limit"
                break
            if generation_complete(plan_hash, gpu):
                reason = "frozen_generation_plan_completed"
                break
            if generation_aborted(plan_hash):
                reason = "frozen_generation_driver_aborted"
                break
            time.sleep(.5)
    finally:
        exit_code = release_child(child)
        record = record or dict(pid=child.pid, wrapper_pid=os.getpid(), gpu=gpu, port=port,
                                launched_unix=started, plan_sha256=plan_hash)
        record.update(state="released", stopped_unix=time.time(), occupied_seconds=time.monotonic() - monotonic_start,
                      exit_code=exit_code, reason=reason, residual_group_members=[])
        save(record_path(gpu), record)
        with (OUT / f"server_sessions_gpu{gpu}.jsonl").open("a") as handle:
            handle.write(json.dumps(record) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        save(OUT / f"runtime_completion_gpu{gpu}.json", dict(live=False, session=record,
                                                             cumulative_seconds=used + record["occupied_seconds"]))
        write_aggregate_completion()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", choices=("status", "start", "serve", "stop"), default="status")
    parser.add_argument("--gpu", type=int, choices=tuple(GPU_PORTS))
    args = parser.parse_args()
    if args.action in ("start", "serve"):
        if args.gpu is None:
            parser.error("start/serve requires an explicit --gpu 1 or --gpu 2")
        OUT.mkdir(parents=True, exist_ok=True)
        with (OUT / f"runtime_gpu{args.gpu}.lock").open("a") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            serve(args.gpu)
    elif args.action == "stop":
        print(json.dumps([stop(gpu) for gpu in ([args.gpu] if args.gpu is not None else GPU_PORTS)]))
    else:
        cards = [args.gpu] if args.gpu is not None else GPU_PORTS
        services = {str(gpu): status(gpu) for gpu in cards}
        print(json.dumps(dict(services=services, live=any(value["live"] for value in services.values()),
                              cumulative_gpu_seconds=sum(value["completed_seconds"] for value in services.values()))))


if __name__ == "__main__":
    main()
