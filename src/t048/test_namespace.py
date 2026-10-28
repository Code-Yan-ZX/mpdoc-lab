from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.t048 import namespace as n


class NamespaceTests(unittest.TestCase):
    def setUp(self):
        # /tmp is intentionally hidden in the child. Keep the test repository
        # in the artifact volume, matching the real workspace topology.
        Path(n.ART).mkdir(parents=True,exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix='namespace-test-',dir=n.ART)
        self.base = Path(self.temporary.name)
        self.root, self.art, self.old = self.base/'repo', self.base/'art/T048', self.base/'art/T045'
        self.out = self.root/'research/results/T048'
        self.workspaces = self.old/'docpilot_workspaces'
        self.cache = self.root/'runs/.workspace/llm_images'
        self.tokenizer = self.base/'tiktoken_cache'
        for path in (self.root,self.art,self.out,self.workspaces,self.cache,self.tokenizer):path.mkdir(parents=True,exist_ok=True)
        (self.workspaces/'sample').mkdir()
        (self.workspaces/'sample/source.txt').write_text('original workspace')
        (self.cache/'cached.jpeg').write_bytes(b'original cache')
        (self.tokenizer/'encoding').write_bytes(b'already downloaded encoding')
        (self.root/'sealed.txt').write_text('read only host root')
        self.patcher = patch.multiple(n, ROOT=self.root, ART=self.art, OUT=self.out, ORIGINAL_ART=self.old,
                                     HOST_TIKTOKEN_CACHE=self.tokenizer)
        self.patcher.start()

    def tearDown(self):
        self.patcher.stop()
        self.temporary.cleanup()

    def test_independent_copy_inventory_and_no_hardlinks(self):
        spec=n.prepare_namespace('preflight')
        self.assertTrue(n.verify_host_unchanged(spec)['passed'])
        for host,clone in ((self.workspaces,Path(spec['clone_workspaces'])),(self.cache,Path(spec['clone_cache']))):
            self.assertEqual(n.inventory(host),n.inventory(clone))
            for item in host.rglob('*'):
                if item.is_file():
                    duplicate=clone/item.relative_to(host)
                    self.assertNotEqual((item.stat().st_dev,item.stat().st_ino),(duplicate.stat().st_dev,duplicate.stat().st_ino))
        Path(spec['clone_workspaces'],'sample/source.txt').write_text('private changed')
        self.assertEqual((self.workspaces/'sample/source.txt').read_text(),'original workspace')
        self.assertTrue(n.verify_host_unchanged(spec)['passed'])

    def test_host_change_is_detected_without_repair(self):
        spec=n.prepare_namespace('integrity')
        (self.cache/'cached.jpeg').write_bytes(b'changed outside namespace')
        with self.assertRaises(RuntimeError):n.verify_host_unchanged(spec)
        self.assertEqual((self.cache/'cached.jpeg').read_bytes(),b'changed outside namespace')

    def test_symlink_sources_rejected_before_copy(self):
        (self.workspaces/'linked').symlink_to(self.cache/'cached.jpeg')
        with self.assertRaises(ValueError):n.prepare_namespace('links')

    def test_spec_cannot_redirect_clone_or_writable_roots(self):
        spec=n.prepare_namespace('boundaries')
        for key,value in [('artifact_root',str(self.old)),('clone_workspaces',str(self.workspaces)),
                          ('host_cache',str(self.cache.parent)),('root',str(self.root.parent))]:
            bad=dict(spec,**{key:value})
            with self.assertRaises(ValueError):n.build_command(bad,sys.executable,['-c','pass'])
        with self.assertRaises(ValueError):n.prepare_namespace('../traversal')

    def test_command_preserves_paths_pid_namespace_and_separate_arguments(self):
        spec=n.prepare_namespace('command')
        command=n.build_command(spec,sys.executable,['-c','print("no shell")'],disable_network=True)
        self.assertEqual(command[:4],['/usr/bin/bwrap','--ro-bind','/','/'])
        self.assertNotIn('--unshare-pid',command)
        self.assertIn('--unshare-net',command)
        self.assertIn('TIKTOKEN_CACHE_DIR',command)
        self.assertIn(spec['clone_tokenizer_cache'],command)
        self.assertEqual(command[-3:],[sys.executable,'-c','print("no shell")'])
        self.assertIn(str(self.workspaces),command)
        self.assertIn(str(self.cache),command)

    @unittest.skipUnless(shutil.which('bwrap'),'bwrap unavailable')
    def test_real_namespace_changes_only_private_copies(self):
        spec=n.prepare_namespace('actual_cpu')
        script='''import json, os
from pathlib import Path
paths=json.loads(os.environ['T048_TEST_PATHS'])
Path(paths['logical_workspace']).write_text('inside clone')
Path(paths['logical_cache']).write_bytes(b'inside clone cache')
Path(paths['art_output']).write_text('allowed artifact')
Path(paths['out_output']).write_text('allowed result')
try:
 Path(paths['sealed']).write_text('forbidden')
except OSError:
 pass
else:
 raise RuntimeError('Host root became writable')
assert os.getpgid(int(paths['host_parent_pid'])) > 0
'''
        import os
        env=dict(os.environ,T048_TEST_PATHS=json.dumps(dict(
            logical_workspace=str(self.workspaces/'sample/source.txt'),logical_cache=str(self.cache/'cached.jpeg'),
            art_output=str(self.art/'new.txt'),out_output=str(self.out/'new.txt'),
            sealed=str(self.root/'sealed.txt'),host_parent_pid=os.getpid())))
        command=n.build_command(spec,sys.executable,['-c',script],disable_network=True)
        result=subprocess.run(command,text=True,capture_output=True,env=env)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertTrue(n.verify_host_unchanged(spec)['passed'])
        self.assertEqual(Path(spec['clone_workspaces'],'sample/source.txt').read_text(),'inside clone')
        self.assertEqual(Path(spec['clone_cache'],'cached.jpeg').read_bytes(),b'inside clone cache')
        self.assertEqual((self.root/'sealed.txt').read_text(),'read only host root')
        self.assertTrue((self.art/'new.txt').exists())
        self.assertTrue((self.out/'new.txt').exists())

    def test_help_is_side_effect_free(self):
        p=subprocess.run([sys.executable,'-m','src.t048.namespace','--help'],text=True,capture_output=True)
        self.assertEqual(p.returncode,0,p.stderr)
        self.assertFalse((self.art/'runtime').exists())


if __name__=='__main__':unittest.main()
