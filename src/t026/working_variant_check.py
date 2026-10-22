"""CPU-only contract checks of the unscored working SDP configuration.

Original agent reply functions are AST-extracted and run with fake rendering
and fake model functions. The actual T021 worker is replaced by a call recorder.
No encoder, API client, model, GPU service or evaluated answer is executed.
"""
from __future__ import annotations

import argparse
import ast
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

from src.t026 import working_variant as working


ROOT = Path(__file__).resolve().parents[2]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def extract_functions(path, names, namespace):
    tree = ast.parse(path.read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in functions} != set(names):
        raise ValueError("Agent function inventory changed")
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


def check():
    from src.t021 import baselines, transport, worker

    protected = sorted(set((ROOT / "src/t021").glob("*.py")) | {
        ROOT / "agent/reasoning_agent.py", ROOT / "agent/retriever_agent.py",
        ROOT / "pipeline/run_simpledoc_chat.py", ROOT / "pipeline/groupchat_controller.py",
        ROOT / "modules/step02_page_retrieval.py", ROOT / "modules/step03_target_page_qa.py",
        ROOT / "prompts/page_retrieval_prompt.txt", ROOT / "prompts/doc_qa_prompt.txt",
        ROOT / "research/results/T021/run_freeze.json",
        ROOT / "research/results/T025/baseline_snapshot.json",
    })
    before = {str(path.relative_to(ROOT)): sha(path) for path in protected}
    assertions = []

    def require(condition, label):
        if not condition:
            raise AssertionError(label)
        assertions.append(label)

    info = working.describe()
    old = baselines._args("sdp", "http://127.0.0.1:8044/v1", "docmemo-model", 16384, 20261021)
    new = working.override_args(baselines._args, "sdp", "http://127.0.0.1:8044/v1",
                                "docmemo-model", 16384, 20261021)
    differences = {key for key in vars(old) if vars(old)[key] != vars(new)[key]}
    require(differences == {"max_pages", "max_call_retries"}, "actual argument differences are exactly the two removed settings")
    require((old.max_pages, old.max_call_retries) == (9, 3), "historical SDP settings remain 9 pages and 3 total attempts")
    require((new.max_pages, new.max_call_retries) == (0, 1), "working SDP settings are uncapped and 1 total attempt")
    for key in vars(old):
        if key not in differences:
            require(vars(old)[key] == vars(new)[key], "preserved argument: " + key)
    try:
        working.override_args(baselines._args, "sd", "endpoint", "model", 1, 0)
    except ValueError:
        require(True, "non-SDP method rejected")
    else:
        require(False, "non-SDP method rejected")
    for task in ("T010", "T014", "T021", "T022", "T023", "T024", "T025"):
        try:
            working.validate_output(ROOT / "research/results" / task / "sdp")
        except ValueError:
            require(True, "historical output rejected: " + task)
        else:
            require(False, "historical output rejected: " + task)
    require(working.validate_output(working.DEFAULT_OUTPUT) == working.DEFAULT_OUTPUT.resolve(), "new default output is accepted")

    with tempfile.TemporaryDirectory(prefix="t026-working-contract-") as directory:
        temporary = Path(directory)
        pages = list(range(1, 21))
        images_seen, qa_calls, retrieval_calls = [], [], []

        def fake_render(pdf_path, page_numbers, image_dpi, extract_text=False):
            images_seen.append(list(page_numbers))
            return ["fake-image" for _ in page_numbers], []

        def qa_failure(*args, **kwargs):
            qa_calls.append({"pages": list(args[6]), "max_call_retries": kwargs["args"].max_call_retries})
            return None

        qa = extract_functions(ROOT / "agent/reasoning_agent.py", ["custom_generate_reply"], {
            "os": os, "json": json, "convert_pdf_pages_to_base64_images": fake_render,
            "query_llm_with_images": qa_failure,
            "postprocess_answer": lambda raw: ("fake-answer", "success"),
        })
        agent = SimpleNamespace(args=SimpleNamespace(**vars(new)), client=None, client_img=None)
        message = [{"content": json.dumps({"doc_id": "fixture.pdf", "question": "fake question",
                                            "relevant_pages": pages, "document_summary": "fixture"})}]
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), patch("time.sleep") as sleep:
            _, reply = qa["custom_generate_reply"](agent, message, None, None)
        require(images_seen == [pages], "original QA agent receives all 20 selected pages when max_pages=0")
        require(qa_calls == [{"pages": pages, "max_call_retries": 1}], "original QA agent makes 1 attempt after a failed model return")
        require(json.loads(reply)["response_type"] == "no_response", "QA failure exits without an outer retry")
        require(not sleep.called, "disabled QA outer retry performs no sleep")

        # A historical setting is used only with fake success, to prove that
        # the same source really used to truncate to nine; no model is run.
        images_seen.clear()
        agent.args.max_pages = 9
        qa["query_llm_with_images"] = lambda *a, **kw: "fake-response"
        with redirect_stdout(io.StringIO()):
            qa["custom_generate_reply"](agent, message, None, None)
        require(images_seen == [pages[:9]], "same original QA function truncates to 9 under the historical setting")

        summaries = temporary / "summaries"
        summaries.mkdir()
        (summaries / "fixture.pdf.json").write_text(json.dumps({"pages": {str(p): "fixture" for p in pages}}))

        def retrieval_failure(*args, **kwargs):
            retrieval_calls.append({"candidates": list(args[1]), "temperature": kwargs["temperature"]})
            return None

        retriever = extract_functions(ROOT / "agent/retriever_agent.py",
            ["_query_cache_key", "custom_generate_reply"], {
                "os": os, "json": json, "hashlib": hashlib,
                "query_llm_for_page_retrieval": retrieval_failure,
                "extract_relevant_pages": lambda raw: [],
                "extract_document_summary": lambda raw: "",
            })
        retriever_args = SimpleNamespace(**vars(new))
        retriever_args.summaries_dir = str(summaries)
        key = retriever["_query_cache_key"]("fixture.pdf", "fake question")
        agent = SimpleNamespace(args=retriever_args, client=None, query_top_pages_cache={key: pages})
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), patch("time.sleep") as sleep:
            _, reply = retriever["custom_generate_reply"](agent, message, None, None)
        require(len(retrieval_calls) == 1, "original retrieval agent makes 1 attempt after a failed model return")
        require(retrieval_calls[0]["candidates"] == [str(p) for p in pages], "candidate cache selection remains unchanged")
        require(json.loads(reply)["error"] == "LLM failed", "retrieval failure exits without an outer retry")
        require(not sleep.called, "disabled retrieval outer retry performs no sleep")

        old_args_fn, old_transport_art, old_worker_art = baselines._args, transport.ART, worker.ART
        captured = {}

        def fake_worker():
            captured["argv"] = list(sys.argv)
            captured["args"] = vars(baselines._args("sdp", "http://127.0.0.1:8044/v1", "docmemo-model", 16384, 20261021))
            captured["transport_art"] = str(transport.ART)
            captured["worker_art"] = str(worker.ART)

        fixture_samples = temporary / "samples.jsonl"
        fixture_samples.write_text("")
        with patch.object(working, "WORKING_ROOT", temporary / "results"), \
             patch.object(working, "ARTIFACT_ROOT", temporary / "artifacts"), \
             patch.object(worker, "main", fake_worker):
            target = temporary / "results/contract/sdp"
            working.execute(fixture_samples, target, "http://127.0.0.1:8044/v1", limit=1)
            require(captured["argv"][captured["argv"].index("--method") + 1] == "sdp", "worker method is explicitly fixed to SDP")
            require(captured["args"] == vars(new), "actual worker receives exactly the two-setting working arguments")
            require(captured["transport_art"] == captured["worker_art"] == str(temporary / "artifacts/contract"), "both wire and trace artifacts are redirected away from T021")
            require((target / "working_config.json").is_file(), "working output carries a separate configuration receipt")
            historical = temporary / "historical"
            historical.mkdir()
            (temporary / "results/symlink").symlink_to(historical, target_is_directory=True)
            try:
                working.validate_output(temporary / "results/symlink/sdp")
            except ValueError:
                require(True, "symlinked result path cannot escape working root")
            else:
                require(False, "symlinked result path cannot escape working root")
            (temporary / "artifacts").mkdir()
            (temporary / "artifacts/art_only").symlink_to(historical, target_is_directory=True)
            try:
                working.artifact_dir(temporary / "results/art_only/sdp")
            except ValueError:
                require(True, "symlinked artifact path cannot escape working root")
            else:
                require(False, "symlinked artifact path cannot escape working root")
        require(baselines._args is old_args_fn, "original argument factory restored after mock worker")
        require(transport.ART == old_transport_art and worker.ART == old_worker_art, "original artifact roots restored after mock worker")

        with patch.object(working, "execute") as execute, redirect_stdout(io.StringIO()):
            working.main([])
        require(not execute.called, "default command only describes and never invokes worker execution")
        with patch.object(working, "execute") as execute, redirect_stdout(io.StringIO()):
            try:
                working.main(["--help"])
            except SystemExit as exc:
                require(exc.code == 0, "help succeeds")
        require(not execute.called, "help never invokes worker execution")

    after = {str(path.relative_to(ROOT)): sha(path) for path in protected}
    require(before == after, "all protected original source and freeze hashes unchanged")
    blocked_modules = [name for name in ("torch", "autogen", "openai", "httpx", "transformers", "colpali_engine") if name in sys.modules]
    require(blocked_modules == [], "no encoder, agent framework, or API client package imported")
    return {
        **info,
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "contract_check": {
            "passed": True, "assertions": len(assertions), "checks": assertions,
            "agent_semantics": {"fake_selected_pages": 20, "working_rendered_pages": 20,
                                "historical_cap_rendered_pages": 9,
                                "failed_qa_outer_attempts": 1, "failed_retrieval_outer_attempts": 1},
            "worker_mock_only": True, "actual_worker_executed": False,
            "model_calls": 0, "judge_calls": 0, "encoder_calls": 0, "gpu_started": False,
            "blocked_packages_imported": blocked_modules,
        },
        "protected_original_sha256": before,
        "working_code_sha256": {
            name: sha(ROOT / name) for name in (
                "pipeline/run_sdp_working.py", "src/t026/working_variant.py", "src/t026/working_variant_check.py")
        },
        "reproduce": "python3 -m src.t026.working_variant_check --output research/results/T026/working_variant.json",
        "describe_command": "python3 pipeline/run_sdp_working.py --describe",
        "future_run_command_not_executed": (
            "python3 pipeline/run_sdp_working.py --run --samples <prepared_samples.jsonl> "
            "--output-dir research/results/T026/working_runs/<run_id>/sdp"
        ),
        "result_limitation": "The historical +36 result belongs to capped/retrying SDP; this working configuration has no accuracy measurement.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = check()
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"passed": True, "assertions": result["contract_check"]["assertions"],
                      "changed_agent_settings": result["changed_agent_settings"],
                      "model_calls": 0, "encoder_calls": 0, "output": str(args.output) if args.output else None},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
