"""Verify the legacy max_iter=2 prefix without model or network requests.

The actual legacy controller, prompt formatters, QA image renderer/alignment,
and response parser run unchanged. Only the two client constructors are replaced
in this process with deterministic clients that capture their create() inputs.
No historical artifacts or baseline source files are written.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import io
import json
from pathlib import Path
import socket
import sys
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def digest(value):
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify():
    from src.t021 import baselines

    retriever, reasoner, controller = baselines._load("sdp")
    sample = json.loads((ROOT / "data/MMLongBench/samples.json").read_text())[0]
    requests = []
    denied_network_attempts = []

    class MockClient:
        total_usage_summary = {}
        actual_usage_summary = {}

        def __init__(self, stage):
            self.stage = stage

        def create(self, **payload):
            requests.append({"stage": self.stage, "payload": copy.deepcopy(payload)})
            if self.stage == "retrieval":
                content = ("<document_summary>fixed diagnostic summary</document_summary>"
                           "<selected_pages>1</selected_pages>")
            else:
                content = "<scratchpad>mock</scratchpad><answer>fixed mock final</answer>"
            message = SimpleNamespace(content=content)
            return SimpleNamespace(choices=[SimpleNamespace(
                finish_reason="stop", message=message)])

    def deny_network(*args, **kwargs):
        denied_network_attempts.append(True)
        raise AssertionError("prefix_check must not make network requests")

    runs = {}
    # The real renderer reads one local page; only the LLM clients are mocked.
    # Constructors are restored when this block ends.
    with patch.object(retriever, "initialize_client", lambda *a, **k: MockClient("retrieval")), \
            patch.object(reasoner, "initialize_client", lambda *a, **k: MockClient("qa")), \
            patch.object(socket, "create_connection", deny_network), \
            patch.object(socket.socket, "connect", deny_network):
        for rounds in (2, 3):
            requests.clear()
            args = baselines._args("sdp", "http://127.0.0.1:1/v1",
                                   "docmemo-model", 16384, 20261022)
            args.max_iter = rounds
            with contextlib.redirect_stdout(io.StringIO()):
                manager = controller.create_groupchat(args)
                manager.initiate_chat(
                    message={"content": json.dumps(sample, ensure_ascii=False)},
                    recipient=manager.groupchat.agents[0], cache=None)
            runs[rounds] = {
                "requests": copy.deepcopy(requests),
                "messages": copy.deepcopy(manager.groupchat.messages),
            }

    assert not denied_network_attempts
    assert [item["stage"] for item in runs[2]["requests"]] == ["retrieval", "qa"]
    assert [item["stage"] for item in runs[3]["requests"]] == ["retrieval", "qa", "retrieval"]
    assert runs[2]["requests"] == runs[3]["requests"][:2]
    assert runs[2]["messages"] == runs[3]["messages"][:2]
    assert len(runs[2]["messages"]) == 2
    assert len(runs[3]["messages"]) == 3

    def summary(run):
        return {
            "request_count": len(run["requests"]),
            "request_stages": [item["stage"] for item in run["requests"]],
            "request_sha256": [digest(item["payload"]) for item in run["requests"]],
            "message_names": [message.get("name") for message in run["messages"]],
            "message_sha256": [digest(message) for message in run["messages"]],
        }

    sources = [
        "src/t023/prefix_check.py", "src/t021/baselines.py",
        "src/t021/response.py", "pipeline/groupchat_controller.py",
        "agent/retriever_agent.py", "agent/reasoning_agent.py",
        "modules/step02_page_retrieval.py", "modules/step03_target_page_qa.py",
        "prompts/page_retrieval_prompt.txt", "prompts/doc_qa_prompt.txt",
    ]
    import autogen

    groupchat_source = Path(autogen.__file__).parent / "agentchat/groupchat.py"
    return {
        "test": "T023 legacy max_iter=2 vs 3 no-model prefix check",
        "passed": True,
        "sample": {"doc_id": sample["doc_id"], "question": sample["question"]},
        "mock_selected_pages": [1],
        "mocked": ["retriever.initialize_client", "reasoner.initialize_client"],
        "real_local_rendering": True,
        "model_requests": 0,
        "network_attempts": len(denied_network_attempts),
        "wire_transport_installed": False,
        "scope": "Formatter/client inputs; actual normalized HTTP equality is audited by the T023 runner.",
        "request_prefix_equal": True,
        "message_prefix_equal": True,
        "max_iter2": summary(runs[2]),
        "max_iter3": summary(runs[3]),
        "interpretation": (
            "max_iter=2 executes the unchanged first selection and QA, then stops. "
            "max_iter=3 adds one retrieval whose output cannot affect that completed QA. "
            "T023 is a new two-message diagnostic configuration, not a replacement T021 baseline."
        ),
        "source_sha256": {str(ROOT / source): file_digest(ROOT / source)
                          for source in sources},
        "autogen_groupchat_source": str(groupchat_source),
        "autogen_groupchat_sha256": file_digest(groupchat_source),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=ROOT / "research/results/T023/prefix_check.json")
    args = parser.parse_args()
    result = verify()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"passed": result["passed"], "model_requests": 0,
                      "request_prefix_equal": True, "output": str(args.output)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
