"""CPU fault injection for T057; every model/HTTP/process boundary is mocked."""
import base64
import copy
from contextlib import ExitStack, contextmanager
import gzip
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import MagicMock, Mock, patch

from src.t057 import common, service, transport as tr


def completion(n=1):
    return {"id": "cpu-only", "choices": [
        {"index": i, "finish_reason": "stop", "message": {"content": "[]"}}
        for i in range(n)],
        "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}}


@contextmanager
def fixture(status=200, body=None, exception=None):
    with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
        root = Path(directory)
        art, out = root / "art", root / "out"
        art.mkdir(); out.mkdir()
        stack.enter_context(patch.object(tr, "ART", art))
        stack.enter_context(patch.object(tr, "OUT", out))
        identity = {"role": "fixture", "service_ready_sha256": "cpu", "pid": 123, "proc_start_ticks": "45"}
        stack.enter_context(patch.object(tr, "ready_identity", return_value=identity))
        client = Mock()
        client.__enter__ = Mock(return_value=client)
        client.__exit__ = Mock(return_value=False)
        client.post.side_effect = exception
        response = Mock(status_code=status)
        value = completion() if body is None else body
        response.content = value if isinstance(value, bytes) else json.dumps(value).encode()
        client.post.return_value = response
        stack.enter_context(patch("httpx.Client", return_value=client))
        plan = {"deadline_unix": time.time() + 3600, "max_generation_requests": 20,
                "max_extraction_http_per_case": 10, "max_reader_http_per_case": 10,
                "extractor": {"max_tokens": 8192}, "services": {
                    "extractor": {"port": 13001, "model_alias": "author-4b", "max_images": 32},
                    "mineru": {"port": 13002, "model_alias": "mineru-1.2b", "max_images": 32},
                    "reader": {"port": 13003, "model_alias": "fixed-9b", "max_images": 256}}}
        case = {"sample_id": "cpu-fixture", "split": "interface", "seed": 257}
        yield plan, case, art, out, client


def payload(plan, role="extractor", n=1, images=0):
    content = [{"type": "text", "text": "Question-independent synthetic fixture."}]
    content.extend({"type": "image_url", "image_url": {
        "url": "data:image/png;base64," + base64.b64encode(b"cpu-image").decode()}}
        for _ in range(images))
    return {"model": plan["services"][role]["model_alias"], "n": n,
            "messages": [{"role": "user", "content": content}]}


def dispatch(rec, plan, data=None, role="extractor", stage="page0001/episode001/agent/http00001"):
    return rec.post_json(f"http://127.0.0.1:{plan['services'][role]['port']}/v1",
                         data if data is not None else payload(plan, role), role, stage)


class TransportTests(unittest.TestCase):
    def test_exact_replay_no_http_no_budget_and_payload_change_rejected(self):
        with fixture() as (plan, case, art, out, client):
            original = tr.Recorder(plan, "plan-sha", case, "X")
            result = dispatch(original, plan)
            budget = (out / "generation_budget.json").read_bytes()
            replay = tr.Recorder(plan, "plan-sha", case, "X")
            self.assertEqual(dispatch(replay, plan), result)
            self.assertEqual(client.post.call_count, 1)
            self.assertEqual((out / "generation_budget.json").read_bytes(), budget)
            changed = payload(plan)
            changed["messages"][0]["content"][0]["text"] = "Changed input"
            with self.assertRaises(tr.Abort):
                dispatch(replay, plan, changed)
            self.assertEqual(client.post.call_count, 1)
            self.assertEqual(replay.summary()["physical_requests"], 1)

    def test_received_failure_semantics_identical_on_replay(self):
        bad_usage = completion(); bad_usage.pop("usage")
        bad_total = completion(); bad_total["usage"]["total_tokens"] = 11
        negative = completion(); negative["usage"] = dict(prompt_tokens=-1, completion_tokens=3, total_tokens=2)
        null_choices = completion(); null_choices["choices"] = None
        for status, body, error in [
            (429, completion(), tr.Abort), (503, completion(), tr.Abort),
            (400, {"error": "fixture"}, tr.KnownFailure),
            (200, bad_usage, tr.Abort), (200, bad_total, tr.Abort),
            (200, negative, tr.Abort), (200, null_choices, tr.KnownFailure),
            (200, completion(0), tr.KnownFailure), (200, b"not-json", tr.KnownFailure),
        ]:
            with self.subTest(status=status, body=body), fixture(status, body) as (plan, case, art, out, client):
                for _ in range(2):
                    rec = tr.Recorder(plan, "plan-sha", case, "X")
                    with self.assertRaises(error): dispatch(rec, plan)
                self.assertEqual(client.post.call_count, 1)
                self.assertEqual(len(tr.rows(out / "generation_requests.jsonl")), 2)

    def test_unknown_transport_has_one_attempt_and_blocks_restart(self):
        with fixture(exception=OSError("synthetic uncertain delivery")) as (plan, case, art, out, client):
            rec = tr.Recorder(plan, "plan-sha", case, "X")
            with self.assertRaises(tr.Abort): dispatch(rec, plan)
            events = tr.rows(out / "generation_requests.jsonl")
            self.assertEqual([e["event"] for e in events], ["start", "end"])
            self.assertEqual(events[-1]["outcome"], "unknown")
            self.assertIsNone(events[-1]["usage"])
            with self.assertRaises(tr.Abort): tr.Recorder(plan, "plan-sha", case, "X")
            self.assertEqual(client.post.call_count, 1)

    def test_unsettled_start_blocks_dispatch(self):
        with fixture() as (plan, case, art, out, client):
            tr.append(out / "generation_requests.jsonl", {
                "event": "start", "request_id": "pending", "plan_sha256": "plan-sha"})
            with self.assertRaises(tr.Abort): tr.Recorder(plan, "plan-sha", case, "X")
            client.post.assert_not_called()

    def test_stable_stage_seed_and_distinct_semantic_attempts(self):
        with fixture() as (plan, case, art, out, client):
            rec = tr.Recorder(plan, "plan-sha", case, "X")
            stages = [f"page0001/episode{i:03d}/agent/http{i:05d}" for i in range(1, 4)]
            for stage in stages: dispatch(rec, plan, stage=stage)
            replay = tr.Recorder(plan, "plan-sha", case, "X")
            for stage in reversed(stages): dispatch(replay, plan, stage=stage)
            self.assertEqual(client.post.call_count, 3)
            seeds = [call.kwargs["json"]["seed"] for call in client.post.call_args_list]
            self.assertEqual(len(set(seeds)), 3)

    def test_physical_images_measured_at_32_and_256_limits(self):
        for role, arm, limit in [("extractor", "X", 32), ("reader", "A", 256)]:
            with self.subTest(role=role), fixture() as (plan, case, art, out, client):
                rec = tr.Recorder(plan, "plan-sha", case, arm)
                dispatch(rec, plan, payload(plan, role, images=limit), role=role)
                with self.assertRaises(tr.KnownFailure):
                    dispatch(rec, plan, payload(plan, role, images=limit + 1), role=role, stage="overflow")
                self.assertEqual(client.post.call_count, 1)
                start = tr.rows(out / "generation_requests.jsonl")[0]
                self.assertEqual(len(start["images"]), limit)
                self.assertEqual(start["images"][0]["bytes"], len(b"cpu-image"))

    def test_reader_multiplicity_and_output_contract(self):
        for arm, n, cap in [("A", 1, 4096), ("B", 1, 4096), ("L", 8, 16384)]:
            with self.subTest(arm=arm), fixture(body=completion(n)) as (plan, case, art, out, client):
                rec = tr.Recorder(plan, "plan-sha", case, arm)
                dispatch(rec, plan, payload(plan, "reader", n), role="reader")
                wire = client.post.call_args.kwargs["json"]
                self.assertEqual(wire["max_tokens"], cap)
                self.assertEqual(wire["chat_template_kwargs"], {"enable_thinking": False})
                self.assertEqual(wire["seed"], case["seed"])
                with self.assertRaises(tr.Abort):
                    dispatch(rec, plan, payload(plan, "reader", n + 1), role="reader", stage="bad-n")
                self.assertEqual(client.post.call_count, 1)

    def test_wrong_endpoint_alias_nonlocal_images_and_duplicate_extra_rejected(self):
        with fixture() as (plan, case, art, out, client):
            rec = tr.Recorder(plan, "plan-sha", case, "X")
            with self.assertRaises(tr.Abort):
                rec.post_json("http://127.0.0.1:13002/v1", payload(plan), "extractor", "wrong-port")
            data = payload(plan); data["model"] = "fixed-9b"
            with self.assertRaises(tr.Abort): dispatch(rec, plan, data)
            data = payload(plan, images=1)
            data["messages"][0]["content"][1]["image_url"]["url"] = "https://invalid/image.png"
            with self.assertRaises(tr.Abort): dispatch(rec, plan, data)
            data = payload(plan); data["extra_body"] = {"model": data["model"]}
            with self.assertRaises(tr.Abort): dispatch(rec, plan, data)
            client.post.assert_not_called()

    def test_budget_caps_do_not_dispatch_or_zero_fill_remaining_cases(self):
        for limit_key, error in [("max_generation_requests", tr.Abort),
                                 ("max_extraction_http_per_case", tr.KnownFailure)]:
            with self.subTest(limit=limit_key), fixture() as (plan, case, art, out, client):
                plan[limit_key] = 1
                rec = tr.Recorder(plan, "plan-sha", case, "X")
                dispatch(rec, plan)
                with self.assertRaises(error): dispatch(rec, plan, stage="episode2")
                self.assertEqual(client.post.call_count, 1)
                self.assertEqual(json.loads((out / "generation_budget.json").read_text())["reserved"], 1)
                self.assertEqual(len(tr.rows(out / "generation_requests.jsonl")), 2)

    def test_changed_response_wire_blocks_restart(self):
        with fixture() as (plan, case, art, out, client):
            dispatch(tr.Recorder(plan, "plan-sha", case, "X"), plan)
            end = tr.rows(out / "generation_requests.jsonl")[-1]
            Path(end["response"]["path"]).write_bytes(b"tampered")
            with self.assertRaises((tr.Abort, ValueError)):
                tr.Recorder(plan, "plan-sha", case, "X")
            self.assertEqual(client.post.call_count, 1)

    def test_deadline_prevents_http(self):
        with fixture() as (plan, case, art, out, client):
            plan["deadline_unix"] = time.time() - 1
            with self.assertRaises(tr.Abort): dispatch(tr.Recorder(plan, "plan-sha", case, "X"), plan)
            client.post.assert_not_called()


class IdentityAndManifestTests(unittest.TestCase):
    def test_deadline_must_be_finite_number_and_public_load_skips_private_manifest(self):
        with tempfile.TemporaryDirectory() as directory, patch.object(common, "verify_manifest") as verify:
            path = Path(directory) / "plan.json"
            plan = {"experiment": "T057", "arms": ["A", "B", "L"],
                    "deadline_unix": time.time() + 3600,
                    "manifest": {"/synthetic/public": "cpu"},
                    "private_manifest": {"/synthetic/private": "not-read"}}
            path.write_text(json.dumps(plan))
            common.load_plan(path)
            self.assertNotIn("private_manifest", verify.call_args.args[0])
            for bad in (float("nan"), float("inf"), float("-inf"), True, "future"):
                path.write_text(json.dumps({**plan, "deadline_unix": bad}))
                with self.subTest(deadline=bad), self.assertRaises(ValueError): common.load_plan(path)

    def test_service_identity_requires_pid_ticks_owned_port_config_and_unreleased(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); d = root / "services" / "reader"; d.mkdir(parents=True)
            cfg = {"port": 13003, "model_alias": "fixed-9b", "max_model_len": 131072}
            plan = {"services": {"reader": cfg}, "_sha256": "plan-sha"}
            record = {"config": cfg, "plan_sha256": "plan-sha", "pid": 123, "proc_start_ticks": "45"}
            tr.save(d / "server_ready.json", record)
            with patch.object(tr, "ART", root), patch.object(tr, "process_start_ticks", return_value="45") as ticks, \
                    patch.object(tr, "listener_owned", return_value=True) as owned:
                self.assertEqual(tr.ready_identity(plan, "reader")["pid"], 123)
                ticks.return_value = "different"
                with self.assertRaises(tr.Abort): tr.ready_identity(plan, "reader")
                ticks.return_value = "45"; owned.return_value = False
                with self.assertRaises(tr.Abort): tr.ready_identity(plan, "reader")
                owned.return_value = True
                for field, value in [("plan_sha256", "foreign"), ("config", {**cfg, "port": 9999})]:
                    tr.save(d / "server_ready.json", {**record, field: value})
                    with self.assertRaises(tr.Abort): tr.ready_identity(plan, "reader")
                tr.save(d / "server_ready.json", record)
                tr.save(d / "server_released.json", {})
                with self.assertRaises(tr.Abort): tr.ready_identity(plan, "reader")

    def test_acquisition_files_and_legacy_checks_manifest_formats(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); model = root / "model"; model.mkdir()
            weights = model / "fixture.safetensors"; weights.write_bytes(b"synthetic weights")
            inventory = [{"path": str(weights), "bytes": weights.stat().st_size, "sha256": tr.sha(weights)}]
            verification = root / "verification.json"
            cfg = {"model_path": str(model), "verification_path": str(verification)}
            for key in ("files", "checks"):
                tr.save(verification, {"status": "PASS", key: inventory})
                self.assertEqual(service.verify_model(cfg)["status"], "PASS")
            weights.write_bytes(b"changed weights")
            with self.assertRaises(RuntimeError): service.verify_model(cfg)
            tr.save(verification, {"siblings": [{"rfilename": "fixture.safetensors"}]})
            with self.assertRaises(ValueError): service.verify_model(cfg)


class CompilerEnvironmentTests(unittest.TestCase):
    def test_explicit_toolkit_overrides_bad_inherited_list_without_global_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            art=Path(directory); cuda=art/'cuda'; workspace=art/'workspace'
            for rel in ('bin/nvcc','include/cuda.h','lib64/libcudart.so'):
                p=cuda/rel;p.parent.mkdir(parents=True,exist_ok=True);p.touch()
            cfg=dict(gpu=0,cuda_home=str(cuda),flashinfer_workspace_base=str(workspace))
            with patch.object(service,'ART',art), patch.dict(service.os.environ,
                    {'CUDA_HOME':'/bad:/bad','FLASHINFER_JIT_VERBOSE':'1','CUDA_VISIBLE_DEVICES':'2'}):
                env=service.child_environment(cfg)
                self.assertEqual(env['CUDA_HOME'],str(cuda))
                self.assertEqual(env['CUDACXX'],str(cuda/'bin/nvcc'))
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'],'0')
                self.assertEqual(env['FLASHINFER_JIT_DEBUG'],'0')
                self.assertNotIn('FLASHINFER_JIT_VERBOSE',env)
                self.assertEqual(service.os.environ['CUDA_HOME'],'/bad:/bad')
                self.assertEqual(service.os.environ['CUDA_VISIBLE_DEVICES'],'2')

    def test_explicit_toolkit_rejects_colon_list(self):
        with self.assertRaisesRegex(ValueError,'one explicit absolute'):
            service.child_environment(dict(gpu=0,cuda_home='/bad:/bad'))


class ServiceOwnerTests(unittest.TestCase):
    @contextmanager
    def owner(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory); art, out = root / "art", root / "out"
            now = [1000.0]
            cfg = {"gpu": 0, "memory": .36, "port": 13001}
            plan = {"deadline_unix": 5000., "service_seconds": 4000,
                    "startup_seconds": 30, "services": {"extractor": cfg}}
            stack.enter_context(patch.object(service, "ART", art))
            stack.enter_context(patch.object(service, "OUT", out))
            stack.enter_context(patch.object(service, "load_plan", return_value=(plan, "cpu-plan", out)))
            stack.enter_context(patch.object(service, "command", return_value=["synthetic-no-process"]))
            stack.enter_context(patch.object(service, "snapshot", return_value=[]))
            stack.enter_context(patch.object(service, "memory_feasible", return_value={"feasible": True}))
            stack.enter_context(patch.object(service.time, "time", side_effect=lambda: now[0]))
            stack.enter_context(patch.object(service.time, "sleep", return_value=None))
            stack.enter_context(patch.object(service.signal, "signal", return_value=None))
            socket = MagicMock(); socket.__enter__.return_value = socket; socket.connect_ex.return_value = 1
            stack.enter_context(patch.object(service.socket, "socket", return_value=socket))
            verify = stack.enter_context(patch.object(service, "verify_model", return_value={"status": "PASS"}))
            popen = stack.enter_context(patch.object(service.subprocess, "Popen"))
            stack.enter_context(patch.object(service.urllib.request, "urlopen", side_effect=AssertionError("network forbidden")))
            yield root, art, out, now, verify, popen, stack

    def test_recovery_phase_deadline_cannot_be_reset_by_new_owner(self):
        with self.owner() as (root, art, out, now, verify, popen, stack):
            def phase(cfg):
                # New owner would have 4000 seconds under its local budget,
                # but only 700 remain on the original extraction phase.
                cfg['phase_deadline_unix']=1700.
                return ['synthetic-no-process']
            stack.enter_context(patch.object(service,'command',side_effect=phase))
            plan=service.load_plan.return_value[0]
            plan['services']['extractor']['phase_deadline_unix']=1700.
            def cross(cfg):
                now[0]=1701.;return {'status':'PASS'}
            verify.side_effect=cross
            with self.assertRaises(RuntimeError):service.serve('extractor')
            popen.assert_not_called()
            released=json.loads((art/'services/extractor/server_released.json').read_text())
            self.assertEqual(released['deadline_unix'],1700.)

    def test_crossing_deadline_during_weights_verification_never_launches(self):
        with self.owner() as (root, art, out, now, verify, popen, stack):
            def cross_deadline(cfg):
                now[0] = 5001.
                return {"status": "PASS"}
            verify.side_effect = cross_deadline
            with self.assertRaises(RuntimeError): service.serve("extractor")
            popen.assert_not_called()
            released = json.loads((art / "services/extractor/server_released.json").read_text())
            self.assertFalse(released["launched"])

    def test_stop_marker_during_weights_verification_never_launches(self):
        with self.owner() as (root, art, out, now, verify, popen, stack):
            def stop_owner(cfg):
                (art / "services/extractor/STOP_SERVER").touch()
                return {"status": "PASS"}
            verify.side_effect = stop_owner
            with self.assertRaises(RuntimeError): service.serve("extractor")
            popen.assert_not_called()

    def test_exited_leader_still_cleans_observed_owned_detached_worker(self):
        with self.owner() as (root, art, out, now, verify, popen, stack):
            child = Mock(pid=12345, returncode=0)
            poll_count = [0]
            live_worker = [True]
            def poll():
                poll_count[0] += 1
                return None if poll_count[0] == 1 else 0
            child.poll.side_effect = poll
            child.wait.return_value = 0
            popen.return_value = child
            def ticks(pid):
                if pid == 12345 and poll_count[0] < 2: return "leader-ticks"
                if pid == 23456 and live_worker[0]: return "owned-worker-ticks"
                raise FileNotFoundError("synthetic process gone")
            stack.enter_context(patch.object(service, "process_start_ticks", side_effect=ticks))
            stack.enter_context(patch.object(service, "descendants", side_effect=lambda pid:
                [23456] if poll_count[0] == 1 else []))
            stack.enter_context(patch.object(service, "listener_owned", return_value=False))
            stack.enter_context(patch.object(service.os, "getpgid", return_value=23456))
            killpg = stack.enter_context(patch.object(service.os, "killpg"))
            def kill_owned(pid, sig):
                self.assertEqual(pid, 23456)
                live_worker[0] = False
            kill = stack.enter_context(patch.object(service.os, "kill", side_effect=kill_owned))
            service.serve("extractor")
            kill.assert_called_once_with(23456, service.signal.SIGTERM)
            killpg.assert_not_called()
            released = json.loads((art / "services/extractor/server_released.json").read_text())
            self.assertTrue(released["released"])
            self.assertEqual(released["observed_owned_processes"],
                             {"12345": "leader-ticks", "23456": "owned-worker-ticks"})


if __name__ == "__main__":
    unittest.main()
