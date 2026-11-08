"""CPU orchestration injection: no subprocess, GPU query, HTTP, or judge runs."""
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from src.t057 import controller as ctl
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
def orchestration(*, fail_worker=None, pending_release=None, cleanup_race=False):
    with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
        root = Path(directory); art, out = root / "art", root / "out"
        out.mkdir(); art.mkdir()
        plan_path = root / "plan.json"
        plan = {"deadline_unix": 5000, "worker_python": "cpu-worker", "doclens_python": "cpu-doclens",
                "services": {role: {"memory": mem, "gpu": 0, "port": port}
                             for role, mem, port in [("extractor", .36, 13001), ("mineru", .16, 13002), ("reader", .54, 13003)]}}
        plan_path.write_text(json.dumps(plan))
        now = [1000.0]; owners = {}; workers = []; launches = []; saves = []
        stack.enter_context(patch.object(ctl, "ART", art))
        stack.enter_context(patch.object(ctl, "OUT", out))
        stack.enter_context(patch.object(ctl, "load_plan", return_value=(plan, "cpu-plan", out)))
        stack.enter_context(patch.object(ctl, "sha", return_value="cpu-plan"))
        stack.enter_context(patch.object(ctl, "process_start_ticks", return_value=123))
        stack.enter_context(patch.object(ctl, "snapshot", return_value="cpu-only"))
        stack.enter_context(patch.object(ctl, "memory_feasible", return_value={"feasible": True}))
        stack.enter_context(patch.object(ctl.time, "time", side_effect=lambda: now[0]))
        stack.enter_context(patch.object(ctl.time, "sleep", return_value=None))
        stack.enter_context(patch.object(ctl.signal, "signal", return_value=None))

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
                p = FakeProcess(100 + len(owners), role)
                owners[role] = p
                real_save(art / "services" / role / "server_ready.json", {
                    "plan_sha256": "cpu-plan", "role": role, "config": plan['services'][role],
                    "pid": p.pid, "proc_start_ticks": 123})
                return p
            mode = command[command.index("src.t057.study") + 1]
            split = command[command.index("--split") + 1]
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
            self.assertEqual(stages, ["owner:extractor", "owner:mineru", "extract:interface:",
                "extract:formal:", "owner:reader", "read:interface:A,B", "read:interface:L",
                "reader-gate:interface:", "read:formal:A,B", "read:formal:L", "grade:interface:"])
            self.assertTrue((out / "controller_complete.json").exists())
            self.assertLess(saves.index("services/extractor/stage_complete.json"), saves.index("service_reader_launch.json"))
            self.assertLess(saves.index("services/reader/stage_complete.json"), saves.index("controller_complete.json"))
            self.assertTrue(all(p.poll() is not None for p in owners.values()))
            killpg.assert_not_called()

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


if __name__ == "__main__":
    unittest.main()
