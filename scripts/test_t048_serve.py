"""Offline service-entry/cleanup tests; no subprocesses, signals or model calls."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

spec = importlib.util.spec_from_file_location('t048_service', Path(__file__).with_name('t048_serve.py'))
service = importlib.util.module_from_spec(spec); spec.loader.exec_module(service)


class ServiceTests(unittest.TestCase):
    def test_help_is_read_only(self):
        with patch.object(service, 'serve') as launch, contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(SystemExit) as result:
                service.main(['--help'])
            self.assertEqual(result.exception.code, 0)
            launch.assert_not_called()

    def test_explicit_execute_required(self):
        with patch.object(service, 'serve') as launch, contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as result:
                service.main([])
            self.assertEqual(result.exception.code, 2)
            launch.assert_not_called()

    def test_execute_calls_owner(self):
        with patch.object(service, 'serve') as launch:
            service.main(['--execute'])
            launch.assert_called_once_with()

    def test_changed_original_release_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); (root/'original_server_released.json').write_text('{}')
            with patch.object(service, 'ART', root), patch.object(service.subprocess, 'Popen') as spawn:
                with self.assertRaisesRegex(ValueError, 'incident snapshot'):
                    service.serve()
                spawn.assert_not_called()

    def test_post_spawn_record_write_failure_still_releases_owned_child(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); art = root/'art'; out = root/'out'; art.mkdir(); out.mkdir()
            model = root/'model'; model.write_bytes(b'model'); os.utime(model, (0, 0))
            old = dict(pid=595227, quantization=None, gpus=[2],
                       command=['python', '--port', '8045', '--dtype', 'bfloat16'])
            old_path = art/'original_server_released.json'; old_path.write_text(json.dumps(old))
            weight = dict(status='PASS', started_unix=1,
                          checks=[dict(path=str(model), match=True, bytes=5)]*17)
            (out/'model_manifest_verification.json').write_text(json.dumps(weight))
            child = MagicMock(pid=987654321, returncode=0); child.poll.return_value = None
            def save(path, value):
                if path.name == 'server.json':
                    raise OSError('Simulated full disk')
            with patch.object(service, 'ART', art), patch.object(service, 'OUT', out), \
                 patch.object(service, 'ORIGINAL_RELEASE_SHA256', hashlib.sha256(old_path.read_bytes()).hexdigest()), \
                 patch.object(service, 'snapshot', return_value='2, 49140, 0, 0\n'), \
                 patch.object(service.time, 'time', return_value=service.DEADLINE-1000), \
                 patch.object(service.subprocess, 'Popen', return_value=child) as spawn, \
                 patch.object(service.signal, 'signal'), patch.object(service.os, 'killpg') as kill, \
                 patch.object(service, 'save', side_effect=save):
                with self.assertRaisesRegex(OSError, 'full disk'):
                    service.serve()
                self.assertTrue(spawn.call_args.kwargs['start_new_session'])
                kill.assert_called_once_with(child.pid, service.signal.SIGTERM)
                child.wait.assert_called_once_with(timeout=40)


if __name__ == '__main__':
    unittest.main()
