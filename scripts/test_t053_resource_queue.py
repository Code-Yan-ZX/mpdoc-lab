"""No GPU allocation: preserve failed startup evidence, reject scientific replay."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location('t053_resource_queue', Path(__file__).with_name('t053_resource_queue.py'))
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)


class ResourceRecovery(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.art = Path(self.directory.name)/'art'
        self.out = Path(self.directory.name)/'out'
        (self.art/'logs').mkdir(parents=True); self.out.mkdir()
        self.record = dict(returncode=1, pgid=123456789, pid=123456789, supervisor_pid=123456788)
        (self.art/'server_released.json').write_text(json.dumps(self.record))
        (self.art/'logs/server.log').write_text('ValueError: Free memory on device insufficient\n')
        self.patches = [patch.object(queue, 'ART', self.art), patch.object(queue, 'OUT', self.out),
                        patch.object(queue, 'process_group_alive', return_value=False)]
        for item in self.patches: item.start()

    def tearDown(self):
        for item in reversed(self.patches): item.stop()
        self.directory.cleanup()

    def test_archives_original_bytes_but_keeps_retrieval_and_locks(self):
        for name in ('cases.jsonl','retrieval.jsonl','.server.lock'):
            (self.art/name).write_bytes(b'preserve\n')
        before = (self.art/'server_released.json').read_bytes()
        queue.archive_failed_start(1)
        self.assertEqual((self.art/'service_attempts/attempt01/server_released.json').read_bytes(), before)
        self.assertFalse((self.art/'server_released.json').exists())
        self.assertEqual((self.art/'cases.jsonl').read_bytes(), b'preserve\n')
        self.assertTrue((self.art/'.server.lock').exists())
        receipt = json.loads((self.out/'service_attempts/attempt01.json').read_text())
        self.assertEqual(receipt['scientific_model_requests'], 0)

    def test_any_frozen_plan_blocks_automatic_replacement(self):
        (self.out/'plan.json').write_text('{}')
        with self.assertRaises(RuntimeError): queue.archive_failed_start(1)
        self.assertTrue((self.art/'server_released.json').exists())

    def test_live_owned_group_blocks_archival(self):
        with patch.object(queue, 'process_group_alive', return_value=True):
            with self.assertRaises(RuntimeError): queue.archive_failed_start(1)
        self.assertTrue((self.art/'logs/server.log').exists())


if __name__ == '__main__': unittest.main()
