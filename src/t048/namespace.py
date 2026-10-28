"""Keep legacy absolute paths while all mutable work happens in T048 copies.

Only an explicit CLI subcommand does work. Preparation copies ordinary files
without hard links. The namespace keeps the host root read-only and overlays
the two old logical write locations with private copies. It never controls a
model service and its preflight CLI disables the child's network namespace.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import time
import uuid

from src.t048.common import ROOT, ART, OUT, digest, encoded, immutable, sha

ORIGINAL_ART = Path('/home/yzx/doct/artifacts/T045')
BWRAP = Path('/usr/bin/bwrap')
DEFAULT_PYTHON = '/home/yzx/doct/artifacts/envs/mpdoc/bin/python'
HOST_TIKTOKEN_CACHE = Path('/tmp/data-gym-cache')


def inventory(path):
    """Inventory names and bytes; reject links and special files, never follow them."""
    root = Path(path)
    if root.is_symlink() or not root.is_dir() or root.resolve(strict=True) != root:
        raise ValueError('Inventory requires an existing canonical ordinary directory')
    entries = {}
    for item in sorted(root.rglob('*')):
        info = item.lstat()
        relative = str(item.relative_to(root))
        if stat.S_ISLNK(info.st_mode):
            raise ValueError('Symlinks are forbidden in a mutable namespace source')
        if stat.S_ISDIR(info.st_mode):
            entries[relative] = dict(kind='directory', mode=stat.S_IMODE(info.st_mode))
        elif stat.S_ISREG(info.st_mode):
            entries[relative] = dict(kind='file', bytes=info.st_size, sha256=sha(item),
                                     mode=stat.S_IMODE(info.st_mode))
        else:
            raise ValueError('Special files are forbidden in a namespace source')
    return entries


def _inside(path, parent):
    path, parent = Path(path), Path(parent)
    return path != parent and parent in path.parents


def _paths():
    root, art, out = Path(ROOT), Path(ART), Path(OUT)
    workspaces = Path(ORIGINAL_ART) / 'docpilot_workspaces'
    cache = root / 'runs/.workspace/llm_images'
    for path in (root, art, out, workspaces, cache):
        if not path.is_absolute() or path.is_symlink() or path.resolve(strict=True) != path or not path.is_dir():
            raise ValueError('Namespace roots must be canonical existing directories')
    if not _inside(out, root) or _inside(art, Path(ORIGINAL_ART)) or art == Path(ORIGINAL_ART):
        raise ValueError('T048 output paths overlap original artifacts or leave the repository')
    if art == root or _inside(root, art) or _inside(art, out) or _inside(out, art):
        raise ValueError('Writable namespace roots overlap unexpectedly')
    return root, art, out, workspaces, cache


def validate_spec(spec):
    root, art, out, workspaces, cache = _paths()
    fixed = dict(version=1, root=str(root), artifact_root=str(art), output_root=str(out),
                 host_workspaces=str(workspaces), host_cache=str(cache),
                 host_tokenizer_cache=str(HOST_TIKTOKEN_CACHE),
                 host_pid_namespace_preserved=True)
    if any(spec.get(key) != value for key, value in fixed.items()):
        raise ValueError('Namespace specification changes its approved roots')
    label = spec.get('label')
    if not isinstance(label, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', label):
        raise ValueError('Invalid namespace label')
    location = Path(spec.get('location', ''))
    if not _inside(location, art / 'runtime/namespaces') or location.parent != art / 'runtime/namespaces' / label:
        raise ValueError('Private namespace location leaves its dedicated T048 directory')
    if not re.fullmatch(r'[0-9a-f]{32}', location.name):
        raise ValueError('Namespace identity is not a fresh UUID')
    for key, suffix in (('clone_workspaces', 'docpilot_workspaces'), ('clone_cache', 'llm_images'),
                        ('clone_tokenizer_cache', 'tiktoken_cache')):
        path = Path(spec.get(key, ''))
        if path != location / suffix or path.resolve(strict=True) != path or path.is_symlink() or not path.is_dir():
            raise ValueError('Private write clone is not the canonical prepared directory')
    for key, source in (('host_workspace_inventory', workspaces), ('host_cache_inventory', cache),
                        ('host_tokenizer_inventory', HOST_TIKTOKEN_CACHE)):
        value = spec.get(key)
        if not isinstance(value, dict) or spec.get(key + '_sha256') != digest(value):
            raise ValueError('Host source inventory digest changed')
    if Path(spec.get('spec_path', '')) != location / 'spec.json':
        raise ValueError('Namespace spec path leaves its prepared location')
    return spec


def verify_host_unchanged(spec):
    validate_spec(spec)
    actual_workspaces = inventory(spec['host_workspaces'])
    actual_cache = inventory(spec['host_cache'])
    actual_tokenizer = inventory(spec['host_tokenizer_cache'])
    if (actual_workspaces != spec['host_workspace_inventory'] or
            actual_cache != spec['host_cache_inventory'] or
            actual_tokenizer != spec['host_tokenizer_inventory']):
        raise RuntimeError('Original host workspace or image cache changed')
    return dict(passed=True, workspace_inventory_sha256=digest(actual_workspaces),
                cache_inventory_sha256=digest(actual_cache),
                tokenizer_inventory_sha256=digest(actual_tokenizer), model_api_calls=0, judge_api_calls=0)


def prepare_namespace(label):
    """Create a fresh independent copy and bind the unchanged host inventories."""
    if not isinstance(label, str) or not re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,63}', label):
        raise ValueError('Namespace labels use lowercase letters, digits, underscores and hyphens')
    Path(ART).mkdir(parents=True, exist_ok=True)
    Path(OUT).mkdir(parents=True, exist_ok=True)
    root, art, out, workspaces, cache = _paths()
    before_workspaces, before_cache = inventory(workspaces), inventory(cache)
    before_tokenizer = inventory(HOST_TIKTOKEN_CACHE)
    if not before_tokenizer:
        raise ValueError('The already downloaded offline tiktoken cache is required')
    location = art / 'runtime/namespaces' / label / uuid.uuid4().hex
    location.mkdir(parents=True, exist_ok=False)
    clone_workspaces, clone_cache = location / 'docpilot_workspaces', location / 'llm_images'
    clone_tokenizer = location / 'tiktoken_cache'
    # copy2 creates independent files; no copy-on-write assumptions or hard links.
    shutil.copytree(workspaces, clone_workspaces, copy_function=shutil.copy2, symlinks=False)
    shutil.copytree(cache, clone_cache, copy_function=shutil.copy2, symlinks=False)
    shutil.copytree(HOST_TIKTOKEN_CACHE, clone_tokenizer, copy_function=shutil.copy2, symlinks=False)
    if (inventory(clone_workspaces) != before_workspaces or inventory(clone_cache) != before_cache
            or inventory(clone_tokenizer) != before_tokenizer):
        raise RuntimeError('Private namespace copy differs from the original source inventory')
    for original, clone in ((workspaces, clone_workspaces), (cache, clone_cache),
                            (HOST_TIKTOKEN_CACHE, clone_tokenizer)):
        for relative, value in inventory(original).items():
            if value['kind'] == 'file':
                a, b = (original / relative).stat(), (clone / relative).stat()
                if (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
                    raise RuntimeError('Namespace clone unexpectedly shares a host file inode')
    spec = dict(version=1, label=label, root=str(root), artifact_root=str(art), output_root=str(out),
        location=str(location), spec_path=str(location / 'spec.json'),
        host_workspaces=str(workspaces), host_cache=str(cache),
        host_tokenizer_cache=str(HOST_TIKTOKEN_CACHE), clone_tokenizer_cache=str(clone_tokenizer),
        clone_workspaces=str(clone_workspaces), clone_cache=str(clone_cache),
        host_workspace_inventory=before_workspaces, host_cache_inventory=before_cache,
        host_tokenizer_inventory=before_tokenizer, host_tokenizer_inventory_sha256=digest(before_tokenizer),
        host_workspace_inventory_sha256=digest(before_workspaces), host_cache_inventory_sha256=digest(before_cache),
        created_unix=time.time(), host_pid_namespace_preserved=True,
        generation_payload_rewriting=False, independent_copies_without_hardlinks=True,
        writable_host_locations=[str(art), str(out)], model_api_calls=0, judge_api_calls=0)
    verify_host_unchanged(spec)
    immutable(spec['spec_path'], spec)
    return spec


def build_command(spec, python, args, *, disable_network=False):
    validate_spec(spec)
    if not isinstance(python, str) or not Path(python).is_absolute() or not Path(python).is_file():
        raise ValueError('An explicit absolute Python interpreter is required')
    if not isinstance(args, (tuple, list)) or not all(isinstance(value, str) for value in args):
        raise ValueError('Child arguments must be separate strings')
    if not BWRAP.is_file():
        raise RuntimeError('The verified bwrap executable is unavailable')
    command = [str(BWRAP), '--ro-bind', '/', '/',
        '--bind', spec['artifact_root'], spec['artifact_root'],
        '--bind', spec['output_root'], spec['output_root'],
        '--bind', spec['clone_workspaces'], spec['host_workspaces'],
        '--bind', spec['clone_cache'], spec['host_cache'],
        '--ro-bind', spec['clone_tokenizer_cache'], spec['clone_tokenizer_cache'],
        '--tmpfs', '/tmp', '--proc', '/proc', '--dev', '/dev',
        '--setenv', 'TIKTOKEN_CACHE_DIR', spec['clone_tokenizer_cache'],
        '--die-with-parent', '--chdir', spec['root']]
    if disable_network:
        command.append('--unshare-net')
    return command + [python, *args]


def run_cpu_preflight(spec, python=DEFAULT_PYTHON):
    """Run only the no-client replay module, with a separate network namespace."""
    verify_host_unchanged(spec)
    command = build_command(spec, python, ['-u', '-m', 'src.t048.replay', '--arm', 'D_docpilot',
        '--namespace-child', '--namespace-spec', spec['spec_path']], disable_network=True)
    began = time.time()
    try:
        completed = subprocess.run(command, cwd=ROOT, text=True, capture_output=True, check=False)
    finally:
        host = verify_host_unchanged(spec)
    receipt = dict(namespace_spec_sha256=sha(spec['spec_path']), command=command,
        started_unix=began, ended_unix=time.time(), returncode=completed.returncode,
        stdout=completed.stdout, stderr=completed.stderr, host_verification=host,
        child_network_disabled=True, model_api_calls=0, judge_api_calls=0)
    path = Path(spec['location']) / 'cpu_preflight_receipt.json'
    immutable(path, receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='operation', required=True)
    create = commands.add_parser('prepare')
    create.add_argument('--label', required=True)
    check = commands.add_parser('preflight')
    check.add_argument('--spec', required=True)
    check.add_argument('--python', default=DEFAULT_PYTHON)
    args = parser.parse_args()
    if args.operation == 'prepare':
        spec = prepare_namespace(args.label)
        print(json.dumps(dict(spec_path=spec['spec_path'], sha256=sha(spec['spec_path']), model_api_calls=0)))
    else:
        receipt = run_cpu_preflight(json.loads(Path(args.spec).read_text()), args.python)
        print(json.dumps({key:receipt[key] for key in ('returncode','child_network_disabled','host_verification')}))
        if receipt['returncode']:
            raise SystemExit(receipt['returncode'])


if __name__ == '__main__':
    main()
