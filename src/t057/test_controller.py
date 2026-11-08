"""CPU orchestration injection: no subprocess, GPU query, HTTP, or judge runs."""
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from src.t057 import controller as ctl, service
from src.t057.common import save as real_save
from src.t057.transport import Abort


class FakeProcess:
    def __init__(self, pid, role=None, code=None):
        self.pid, self.role, self.returncode = pid, role, code
        self.signals = []

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired("synthetic", timeout)
        return self.returncode

    def send_signal(self, sig):
        self.signals.append(sig)
        self.returncode = -sig


@contextmanager
def orchestration(*, fail_worker=None, pending_release=None, cleanup_race=False,
                  delayed_ready_role=None, fail_role=None, fail_mineru_during_extractor=False):
    with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
        root = Path(directory); art, out = root / "art", root / "out"
        out.mkdir(); art.mkdir()
        plan_path = root / "plan.json"
        plan = {"deadline_unix": 5000, "worker_python": "cpu-worker", "doclens_python": "cpu-doclens",
                "services": {role: {"memory": mem, "gpu": 0, "port": port}
                             for role, mem, port in [("extractor", .36, 13001), ("mineru", .16, 13002), ("reader", .54, 13003)]}}
        plan_path.write_text(json.dumps(plan))
        now = [1000.0]; owners = {}; workers = []; launches = []; saves = []
        pending_ready = {}
        stack.enter_context(patch.object(ctl, "ART", art))
        stack.enter_context(patch.object(ctl, "OUT", out))
        stack.enter_context(patch.object(ctl, "load_plan", return_value=(plan, "cpu-plan", out)))
        stack.enter_context(patch.object(ctl, "sha", return_value="cpu-plan"))
        stack.enter_context(patch.object(ctl, "process_start_ticks", return_value=123))
        stack.enter_context(patch.object(ctl, "snapshot", return_value="cpu-only"))
        stack.enter_context(patch.object(ctl, "memory_feasible", return_value={"feasible": True}))
        stack.enter_context(patch.object(ctl.time, "time", side_effect=lambda: now[0]))
        stack.enter_context(patch.object(ctl.signal, "signal", return_value=None))

        def publish_ready(role, child):
            real_save(art / "services" / role / "server_ready.json", {
                "plan_sha256": "cpu-plan", "role": role, "config": plan['services'][role],
                "pid": child.pid, "proc_start_ticks": 123})
            saves.append("synthetic_ready/" + role)

        def advance_readiness(seconds):
            if fail_mineru_during_extractor and "extractor" in pending_ready:
                owners["mineru"].returncode = 1
                return
            for role, child in list(pending_ready.items()):
                publish_ready(role, child)
                del pending_ready[role]

        stack.enter_context(patch.object(ctl.time, "sleep", side_effect=advance_readiness))

        def save(path, value):
            path = Path(path); saves.append(str(path.relative_to(out)))
            real_save(path, value)
            if path.name in ("stage_complete.json", "stage_abort.json"):
                role = path.parent.name
                if role in owners:
                    released = role != pending_release
                    real_save(art / "services" / role / "server_released.json", {
                        "plan_sha256": "cpu-plan", "role": role, "config": plan['services'][role],
                        "pid": owners[role].pid, "proc_start_ticks": 123,
                        "released": released, "cleanup_pending_pids": [] if released else [999],
                        "observed_owned_processes": {}, "launched": True})
                    owners[role].returncode = 0

        def popen(command, **kwargs):
            launches.append(list(command))
            if "src.t057.service" in command:
                role = command[command.index("--role") + 1]
                if role == "extractor" and delayed_ready_role == "mineru":
                    assert (art / "services/mineru/server_ready.json").exists(), \
                        "Extractor launched while MinerU was still profiling"
                p = FakeProcess(100 + len(owners), role, code=1 if role == fail_role else None)
                owners[role] = p
                if role != fail_role:
                    if role == delayed_ready_role:
                        pending_ready[role] = p
                    else:
                        publish_ready(role, p)
                return p
            mode = command[command.index("src.t057.study") + 1]
            split = command[command.index("--split") + 1]
            if mode == "extract":
                assert all((art / "services" / role / "server_ready.json").exists()
                           for role in ("mineru", "extractor")), \
                    "Scientific extraction launched before both services were ready"
            code = 1 if (mode, split) == fail_worker else 0
            p = FakeProcess(200 + len(workers), code=code)
            workers.append(p)
            if cleanup_race and len(workers) == 1:
                p.returncode = None
                now[0] = 5001
            return p

        stack.enter_context(patch.object(ctl, "save", side_effect=save))
        stack.enter_context(patch.object(ctl.subprocess, "Popen", side_effect=popen))
        killpg = stack.enter_context(patch.object(ctl.os, "killpg",
            side_effect=ProcessLookupError("synthetic exit between poll and signal") if cleanup_race else None))
        yield plan_path, art, out, launches, owners, workers, saves, killpg


class ControllerTests(unittest.TestCase):
    def test_stage_order_and_release_handoff(self):
        with orchestration() as (path, art, out, launches, owners, workers, saves, killpg):
            ctl.run(path)
            stages = []
            for command in launches:
                if "src.t057.service" in command:
                    stages.append("owner:" + command[command.index("--role") + 1])
                else:
                    mode = command[command.index("src.t057.study") + 1]
                    split = command[command.index("--split") + 1]
                    arms = command[command.index("--arms") + 1:] if "--arms" in command else []
                    stages.append(mode + ":" + split + ":" + ",".join(arms))
            self.assertEqual(stages, ["owner:mineru", "owner:extractor", "extract:interface:",
                "extract:formal:", "owner:reader", "read:interface:A,B", "read:interface:L",
                "reader-gate:interface:", "read:formal:A,B", "read:formal:L", "grade:interface:"])
            self.assertTrue((out / "controller_complete.json").exists())
            self.assertLess(saves.index("services/extractor/stage_complete.json"), saves.index("service_reader_launch.json"))
            self.assertLess(saves.index("services/reader/stage_complete.json"), saves.index("controller_complete.json"))
            self.assertTrue(all(p.poll() is not None for p in owners.values()))
            killpg.assert_not_called()

    def test_readiness_barriers_hold_before_next_owner_and_scientific_work(self):
        for delayed in ("mineru", "extractor"):
            with self.subTest(delayed=delayed), orchestration(delayed_ready_role=delayed) as fixture:
                path, art, out, launches, owners, workers, saves, killpg = fixture
                ctl.run(path)
                self.assertLess(saves.index("service_" + delayed + "_launch.json"),
                                saves.index("synthetic_ready/" + delayed))
                if delayed == "mineru":
                    self.assertLess(saves.index("synthetic_ready/mineru"),
                                    saves.index("service_extractor_launch.json"))
                self.assertLess(saves.index("synthetic_ready/" + delayed), saves.index("worker_latest.json"))
                self.assertEqual(len(workers), 8)

    def test_each_service_startup_failure_blocks_all_later_stages(self):
        for role, expected_roles, expected_workers in [
            ("mineru", {"mineru"}, 0),
            ("extractor", {"mineru", "extractor"}, 0),
            ("reader", {"mineru", "extractor", "reader"}, 2),
        ]:
            with self.subTest(role=role), orchestration(fail_role=role) as fixture:
                path, art, out, launches, owners, workers, saves, killpg = fixture
                with self.assertRaises(Abort): ctl.run(path)
                self.assertEqual(set(owners), expected_roles)
                self.assertEqual(len(workers), expected_workers)
                self.assertTrue(all(p.poll() is not None for p in owners.values()))
                self.assertTrue((out / "workflow_abort.json").exists())
                self.assertFalse((out / "controller_complete.json").exists())

    def test_ready_mineru_dying_during_extractor_startup_blocks_scientific_work(self):
        with orchestration(delayed_ready_role="extractor",
                           fail_mineru_during_extractor=True) as fixture:
            path, art, out, launches, owners, workers, saves, killpg = fixture
            with self.assertRaisesRegex(Abort, "mineru"):
                ctl.run(path)
            self.assertIn("synthetic_ready/mineru", saves)
            self.assertNotIn("synthetic_ready/extractor", saves)
            self.assertEqual(set(owners), {"mineru", "extractor"})
            self.assertFalse(workers)
            self.assertTrue(all(p.poll() is not None for p in owners.values()))
            self.assertTrue((out / "workflow_abort.json").exists())
            self.assertFalse((out / "controller_complete.json").exists())

    def test_interface_failure_never_starts_formal_or_reader_and_cleans_owners(self):
        with orchestration(fail_worker=("extract", "interface")) as (path, art, out, launches, owners, workers, saves, killpg):
            with self.assertRaises(Abort): ctl.run(path)
            self.assertEqual(len(workers), 1)
            self.assertEqual(set(owners), {"extractor", "mineru"})
            self.assertTrue((out / "workflow_abort.json").exists())
            self.assertFalse((out / "controller_complete.json").exists())
            self.assertTrue(all(p.poll() is not None for p in owners.values()))
            self.assertIn("services/extractor/stage_abort.json", saves)
            self.assertIn("services/mineru/stage_abort.json", saves)

    def test_pending_release_blocks_reader_handoff(self):
        with orchestration(pending_release="mineru") as (path, art, out, launches, owners, workers, saves, killpg):
            with self.assertRaises(Abort): ctl.run(path)
            self.assertEqual(len(workers), 2)
            self.assertNotIn("reader", owners)
            self.assertFalse((out / "controller_complete.json").exists())

    def test_no_implicit_controller_retry(self):
        with orchestration() as (path, art, out, launches, owners, workers, saves, killpg):
            real_save(out / "controller_started.json", {"prior": True})
            with self.assertRaises(Abort): ctl.run(path)
            self.assertFalse(launches)

    def test_worker_exit_signal_race_does_not_skip_owner_cleanup(self):
        with orchestration(cleanup_race=True) as (path, art, out, launches, owners, workers, saves, killpg):
            with self.assertRaises(Abort): ctl.run(path)
            self.assertIn("services/extractor/stage_abort.json", saves)
            self.assertIn("services/mineru/stage_abort.json", saves)
            self.assertTrue(all(p.poll() is not None for p in owners.values()))


class ServiceModalityTests(unittest.TestCase):
    def test_explicit_zero_video_preserves_each_role_image_capacity_and_flags(self):
        for role, limit, model_len in [("extractor", 32, 65536), ("mineru", 1, 16384),
                                       ("reader", 256, 131072)]:
            with self.subTest(role=role):
                cfg = dict(python="cpu-python", model_path="/synthetic/model", model_alias=role,
                           port=13001, max_model_len=model_len, memory=.42, max_num_seqs=1,
                           max_num_batched_tokens=4096, max_images=limit)
                if role == "mineru": cfg['logits_processor'] = "synthetic:NoRepeat"
                command = service.command(cfg)
                self.assertEqual(json.loads(command[command.index('--limit-mm-per-prompt') + 1]),
                                 {'image': limit, 'video': 0})
                self.assertEqual(command[command.index('--max-model-len') + 1], str(model_len))
                self.assertIn('--enforce-eager', command)
                if role == "mineru":
                    self.assertEqual(command[command.index('--logits-processors') + 1], "synthetic:NoRepeat")


if __name__ == "__main__":
    unittest.main()
