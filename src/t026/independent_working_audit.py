"""Independent, CPU-only review of the unscored two-toggle SDP work entry.

This never invokes --run, worker.main, run_one, an encoder or a model. Existing
history is hash-checked against the pre-T025 immutable snapshot. Only this new
audit output is written; temporary symlink fixtures live outside the repository.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

from src.t026 import working_variant as working
from src.t021 import baselines, transport, worker


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T026/independent_working_audit.json"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    checks, issues = [], []

    def require(condition, name):
        if not condition:
            issues.append(name)
            raise AssertionError(name)
        checks.append(name)

    receipt_path = ROOT / "research/results/T026/working_variant.json"
    receipt = json.loads(receipt_path.read_text())
    snapshot_path = ROOT / "research/results/T025/baseline_snapshot.json"
    snapshot = json.loads(snapshot_path.read_text())
    require(len(snapshot) == 2613, "immutable pre-T025 snapshot retains2613 source/result files")
    old_checks = []
    for item in snapshot:
        path = ROOT / item["path"]
        actual = sha(path)
        require(actual == item["sha256"], "immutable history unchanged: " + item["path"])
        old_checks.append({"path": item["path"], "sha256": actual, "bytes": path.stat().st_size})

    # Crosscheck source arguments and all model/prompt/budget defaults directly,
    # rather than accepting the first author's prose description.
    original = baselines._args("sdp", "http://127.0.0.1:8044/v1", "docmemo-model", 16384, 20261021)
    modified = working.override_args(baselines._args, "sdp", "http://127.0.0.1:8044/v1", "docmemo-model", 16384, 20261021)
    differences = {key: [vars(original)[key], vars(modified)[key]] for key in vars(original) if vars(original)[key] != vars(modified)[key]}
    require(differences == {"max_pages": [9, 0], "max_call_retries": [3, 1]}, "independently recomputed argument difference is exactly max_pages9to0 and max_call_retries3to1")
    require(receipt["args"] == vars(modified), "receipt matches original T021 argument factory plus exactly two overrides")
    require(original.retrieval_model == original.qa_model == "docmemo-model", "same frozen served model alias retained")
    require(original.max_tokens_retrieval == original.max_tokens_qa == 16384, "same actual T021 output budget retained")
    for key in ["retrieval_prompt_file", "qa_prompt_file", "summaries_dir", "query_top_pages_file", "image_dpi", "extract_text", "text_only", "max_iter", "cache_seed", "retrieval_temperature"]:
        require(vars(original)[key] == vars(modified)[key], "independently preserved field: " + key)
    require(receipt["historical_results_applicable"] is False, "receipt explicitly rejects reuse of historical scores for working configuration")
    require(receipt["status"] == "configuration_only_unscored", "working configuration explicitly unscored")
    require(receipt["contract_check"]["model_calls"] == receipt["contract_check"]["judge_calls"] == receipt["contract_check"]["encoder_calls"] == 0, "receipt declares no model/judge/encoder execution")
    require(receipt["contract_check"]["actual_worker_executed"] is False, "receipt declares no actual worker execution")

    # Re-run harmless public CLI modes behind a socket connection guard. This
    # both catches accidental model dispatch and verifies no heavy packages load.
    commands = [
        ["pipeline/run_sdp_working.py"],
        ["pipeline/run_sdp_working.py", "--describe"],
        ["pipeline/run_sdp_working.py", "--help"],
        ["-m", "src.t026.working_variant_check"],
    ]
    command_checks = []
    for args in commands:
        source = (
            "import socket,runpy,sys; "
            "socket.socket.connect=lambda *a,**k: (_ for _ in ()).throw(RuntimeError('NETWORK_FORBIDDEN_IN_T026_AUDIT')); "
            "sys.argv=" + repr(args[1:] if args[0] == "-m" else args) + "; "
            + ("runpy.run_module('src.t026.working_variant_check',run_name='__main__')" if args[0] == "-m" else "runpy.run_path('pipeline/run_sdp_working.py',run_name='__main__')")
        )
        result = subprocess.run([sys.executable, "-c", source], cwd=ROOT, capture_output=True, text=True, check=False)
        require(result.returncode == 0, "safe CLI succeeds with socket connection blocked: " + " ".join(args))
        require("NETWORK_FORBIDDEN_IN_T026_AUDIT" not in result.stdout + result.stderr, "no network attempt from safe CLI: " + " ".join(args))
        command_checks.append({"arguments": args, "exit_code": result.returncode, "stdout_sha256": hashlib.sha256(result.stdout.encode()).hexdigest(), "stderr": result.stderr, "socket_connect_forbidden": True})
        if "--help" not in args and args[0] != "-m":
            require(json.loads(result.stdout) == working.describe(), "default/describe returns exact independently generated configuration")
        if args[0] == "-m":
            status = json.loads(result.stdout)
            require(status["passed"] is True and status["assertions"] == 67, "independently rerun67 no-model contract assertions")

    # The real worker is never called. Inspect module globals inside the same
    # context it would see, then force an exception and verify full restoration.
    old_args, old_transport, old_worker, old_argv = baselines._args, transport.ART, worker.ART, list(sys.argv)
    with tempfile.TemporaryDirectory(prefix="t026-independent-work-") as temporary:
        temp = Path(temporary)
        with patch.object(working, "WORKING_ROOT", temp / "results"), patch.object(working, "ARTIFACT_ROOT", temp / "artifacts"):
            output = temp / "results/audit/sdp"
            try:
                with working.working_runtime(output) as runtime:
                    require(runtime is worker, "runtime reuses original T021 worker module")
                    require(vars(baselines._args("sdp", "http://127.0.0.1:8044/v1", "docmemo-model", 16384, 20261021)) == vars(modified), "actual runtime argument factory contains exactly two overrides")
                    require(worker.ART == transport.ART == temp / "artifacts/audit", "actual runtime redirects both trace and wire globals")
                    trace_example = worker.ART / "traces" / output.parent.name / "sdp/mmlb-fixture.json"
                    wire_example = transport.ART / "wire/sdp/mmlb-fixture/request.request.json.gz"
                    require(trace_example.is_relative_to(temp / "artifacts") and wire_example.is_relative_to(temp / "artifacts"), "worker and recorder path formulas stay inside isolated artifact root")
                    raise RuntimeError("independent cleanup fixture")
            except RuntimeError as exc:
                require(str(exc) == "independent cleanup fixture", "controlled runtime exception propagated")
            require(baselines._args is old_args and transport.ART == old_transport and worker.ART == old_worker, "all runtime monkeypatches restored even after an exception")
            require(sys.argv == old_argv, "audit context never changes process argv")
            historical = temp / "old"
            historical.mkdir()
            (temp / "results").mkdir()
            (temp / "results/escape").symlink_to(historical, target_is_directory=True)
            try:
                working.validate_output(temp / "results/escape/sdp")
            except ValueError:
                require(True, "independent result symlink escape rejected")
            else:
                require(False, "independent result symlink escape rejected")
            (temp / "artifacts").mkdir()
            (temp / "artifacts/artifact_only").symlink_to(historical, target_is_directory=True)
            try:
                working.artifact_dir(temp / "results/artifact_only/sdp")
            except ValueError:
                require(True, "independent artifact symlink escape rejected")
            else:
                require(False, "independent artifact symlink escape rejected")
    for protected in ["T010", "T014", "T021", "T022", "T023", "T024", "T025"]:
        try:
            working.validate_output(ROOT / "research/results" / protected / "sdp")
        except ValueError:
            require(True, "independent old-result rejection: " + protected)
        else:
            require(False, "independent old-result rejection: " + protected)
    work_files = ["src/t026/working_variant.py", "src/t026/working_variant_check.py", "pipeline/run_sdp_working.py"]
    for name in work_files:
        require(sha(ROOT / name) == receipt["working_code_sha256"][name], "working source matches frozen receipt: " + name)
    source = (ROOT / "src/t026/working_variant.py").read_text()
    tree = ast.parse(source)
    top_imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    require(all(not getattr(n, "module", "").startswith(("torch", "openai", "httpx", "transformers", "autogen")) for n in top_imports), "working module top level has no client/encoder/framework imports")
    require(not any(name in sys.modules for name in ["torch", "openai", "httpx", "transformers", "autogen", "colpali_engine"]), "independent audit imported no client/encoder/framework packages")
    require(not working.DEFAULT_OUTPUT.exists(), "no real working result directory created")
    require(not working.ARTIFACT_ROOT.exists(), "no real working artifact directory created")
    require(worker.ART == Path("/home/yzx/doct/artifacts/T021") and transport.ART == worker.ART, "historical T021 artifact globals restored")
    # Source proves that generation preserves its historical v1 parser. The
    # shared v2 parser remains an offline operation, not a claimed new score.
    require("from src.t021.response import postprocess_answer" in (ROOT / "src/t021/baselines.py").read_text(), "worker keeps historical v1 parser during agent control")
    require("final = trace['final_extraction']" in (ROOT / "src/t021/worker.py").read_text(), "working raw result uses original worker extraction; no automatic offlinev2 rewrite")
    all_bound = {name: sha(ROOT / name) for name in [*work_files, "research/results/T026/working_variant.json", "src/t021/baselines.py", "src/t021/worker.py", "src/t021/transport.py", "src/t021/response.py", "research/results/T025/baseline_snapshot.json", "src/t026/independent_working_audit.py"]}
    result = {
        "task": "T026", "version": "independent_two_toggle_working_configuration_review_v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "passed": True, "assertions": len(checks), "issues": issues, "reviewer": "Independent interaction/provenance audit agent; not working-entry author",
        "changed_agent_settings": differences, "safe_command_checks": command_checks,
        "old_source_and_score_files_hash_verified": len(old_checks), "old_source_and_score_bytes_hash_verified": sum(r["bytes"] for r in old_checks),
        "immutable_snapshot_sha256": sha(snapshot_path), "immutable_files": old_checks,
        "checks": checks, "bound_source_and_receipt_sha256": all_bound,
        "new_model_calls": 0, "new_judge_calls": 0, "new_encoder_calls": 0, "gpu_started": False, "real_run_invoked": False,
        "scope": "Only describe/help and mocked no-model checks executed; original agent/model generation never executed.",
        "result_boundary": "Unscored future working configuration. Historical664correct/+36 belong to original9page/retryingSDP and cannot be assigned to this working variant. Any later raw output follows the original T021 worker/runtime parser; common offlinev2 extraction and scoring would be required before comparing with the fixed v2 benchmark.",
        "isolation": "Future results are confined to repository T026/working_runs/<run_id>/sdp; future trace/wire globals move to artifacts/T026/working_runs/<run_id>. Historical source, scores, frozen configuration, and T021 artifact roots remain unchanged.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"passed": True, "assertions": len(checks), "immutable_old_files": len(old_checks), "output": str(OUT), "model_calls": 0, "real_run_invoked": False}))


if __name__ == "__main__":
    main()
