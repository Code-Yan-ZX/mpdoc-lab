"""Scoped T064 settlement; no action occurs on import.

The controller calls closeout only after generation/judging/analysis. Shared
Markdown is committed from HEAD plus T064-owned edits, never from an unrelated
dirty working copy. Checkpoints use a private index and an atomic branch CAS.
"""
from __future__ import annotations

from datetime import datetime
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from .common import ROOT, OUT, ART, encoded, save, sha

MAX_GIT_BYTES = 50_000_000
EXPORT_CHUNK_BYTES = 45_000_000
ALLOWED_SUFFIXES = {'.json', '.jsonl', '.csv', '.md'}
STATUS_PATH = Path('research/STATUS.md')
DIRECTIVES_PATH = Path('research/USER_DIRECTIVES.md')
REPORT_PATH = Path('research/reports/T064_report.md')


def git(root, *args, env=None, data=None, check=True):
    command = ['git', '-C', str(root), *args]
    try:
        result = subprocess.run(command, input=data, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, env=env, timeout=120 if args[0] == 'push' else 30)
    except subprocess.TimeoutExpired:
        if check:
            raise TimeoutError('git ' + args[0] + ' exceeded its fixed timeout') from None
        return subprocess.CompletedProcess(command, 124, stdout=b'', stderr=b'fixed git timeout')
    if check and result.returncode:
        # Preserve an actionable error without echoing remote URLs/credentials.
        raise RuntimeError('git ' + args[0] + ' failed (exit ' + str(result.returncode) + ')')
    return result


def atomic_text(path, previous, following):
    if path.read_text() != previous:
        raise RuntimeError('Concurrent shared-document edit; preserved: ' + str(path))
    temporary = path.with_name(path.name + f'.t064.{os.getpid()}.tmp')
    try:
        temporary.write_text(following)
        if path.read_text() != previous:
            raise RuntimeError('Concurrent shared-document edit; preserved: ' + str(path))
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def settlement(plan, ph, summary, judge_status, generation_error):
    summary = summary or {}
    expected = summary.get('expected_results', 2182)
    generated, labels = summary.get('generated_results', 0), summary.get('judgments', 0)
    released = (summary.get('runtime') or {}).get('all_recorded_owners_released')
    done = (summary.get('complete') is True and summary.get('status') == 'COMPLETE'
        and generated == labels == expected and expected == 2182
        and (judge_status or {}).get('status') == 'COMPLETE'
        and released is True and not generation_error)
    status = 'DONE' if done else 'BLOCKED' if not generated or released is False else 'PARTIAL'
    text = f'{status}；终态结果{generated}/{expected}、标签{labels}/{expected}，'
    if done and summary.get('formal_effects_reported') is True:
        arms = summary['formal']['arms']
        text += f"base {arms['base']['correct']}/1091、insight {arms['insight']['correct']}/1091；"
        pair = summary['formal']['insight_minus_base']
        text += f"{pair['wins']}胜{pair['losses']}负、差值{pair['delta_pp']:+.3f}pp；"
    else:
        text += '全量未结清，不报告全量点准确率；'
    text += '自有GPU已释放。' if released is True else '自有GPU释放尚未确认。'
    if generation_error:
        text += '生成阶段异常已留存。'
    text += '同作者核心checkpoint复现，创新效能未验证；逐题失败与未知保留，见reports/T064_report.md。'
    return dict(status=status, sentence=text, expected_results=expected, generated_results=generated,
        judgments=labels, owners_released=released, plan_sha256=ph,
        generation_error_present=bool(generation_error), judge_status=(judge_status or {}).get('status'))


def status_text(text, facts, date):
    paragraph = f"**当前结算（{date}，T064）：** {facts['sentence']}"
    parts = text.split('\n\n')
    positions = [i for i, part in enumerate(parts) if part.startswith('**当前')
                 and 'T064' in part.split('：', 1)[0]]
    if len(positions) > 1:
        raise ValueError('Ambiguous T064 current-status paragraph')
    if positions:
        parts[positions[0]] = paragraph
    else:
        parts.insert(1 if parts else 0, paragraph)
    text = '\n\n'.join(parts)
    lines, found = text.splitlines(keepends=True), False
    for i, line in enumerate(lines):
        if not re.match(r'^\|\s*T064\s*\|', line):
            continue
        if found:
            raise ValueError('Duplicate T064 status row')
        cells = line.strip().split('|')
        if len(cells) != 8:
            raise ValueError('Unexpected STATUS table columns')
        cells[4] = ' ' + facts['status'] + ' '
        cells[5] = ' 自有GPU已释放 ' if facts['owners_released'] is True else ' 释放未确认 '
        cells[6] = ' ' + facts['sentence'].replace('|', '/') + ' '
        lines[i] = '|'.join(cells) + ('\n' if line.endswith('\n') else '')
        found = True
    if not found:
        row = f"| T064 | 官方InSight-doc全1091题受控复现（user-directed） | T063,T053 | {facts['status']} | {'自有GPU已释放' if facts['owners_released'] is True else '释放未确认'} | {facts['sentence']} |\n"
        anchor = next((i + 1 for i, line in enumerate(lines) if line.startswith('|---|---|---|')), None)
        if anchor is None:
            raise ValueError('STATUS table not found; no unrelated text rewritten')
        lines.insert(anchor, row)
    return ''.join(lines)


def directives_text(text, facts, date):
    begin, end = '<!-- T064_CLOSEOUT_BEGIN -->', '<!-- T064_CLOSEOUT_END -->'
    block = f'{begin}\n\nT064执行结算（{date}，plan `{facts["plan_sha256"]}`）：{facts["sentence"]}\n\n{end}'
    if begin in text or end in text:
        if text.count(begin) != 1 or text.count(end) != 1 or text.index(begin) > text.index(end):
            raise ValueError('Ambiguous T064 settlement marker')
        left, rest = text.split(begin, 1)
        _, right = rest.split(end, 1)
        return left + block + right
    return text + ('' if text.endswith('\n\n') else '\n' if text.endswith('\n') else '\n\n') + block + '\n'


def complete_timing(out, report, summary, ph):
    """Use durable endpoints only; retain the analyzer's observed elapsed."""
    started, finished = out / 'workflow_started.json', out / 'workflow_complete.json'
    if not summary or not started.exists() or not finished.exists():
        return None
    first, last = json.loads(started.read_text()), json.loads(finished.read_text())
    if any(row.get('plan_sha256') != ph for row in (first, last)):
        raise ValueError('Workflow timing has a foreign plan')
    begin, end = first.get('unix'), last.get('unix')
    if type(begin) not in (int, float) or type(end) not in (int, float) or end < begin:
        raise ValueError('Workflow endpoint times invalid')
    seconds = end - begin
    runtime = summary.setdefault('runtime', {})
    runtime.update(workflow_wall_seconds=seconds,
                   workflow_wall_time_source='workflow_complete.unix - workflow_started.unix; filled at closeout',
                   workflow_wall_endpoint_sha256={'started': sha(started), 'complete': sha(finished)})
    save(out / 'summary.json', summary)
    if report.exists():
        before = report.read_text()
        after = before.replace('最终workflow wall秒None', f'最终workflow wall秒{seconds}')
        if after != before:
            atomic_text(report, before, after)
    return seconds


def output_candidates(root, out, plan, art=ART):
    frozen = {str(Path(p)) for p in plan.get('manifest', {})}
    denied = {'private', 'secrets', 'secret', 'credentials', 'datasets', 'dataset', 'logs', 'log', 'judge_wire', 'generation_wire'}
    inputs = {'truth.jsonl', 'cases.jsonl', 'public_cases.jsonl', 'interface_cases.jsonl', 'documents.jsonl', 'plan.json'}
    result = []
    for path in sorted(out.rglob('*')):
        relative = path.relative_to(out)
        if (any(part.lower() in denied or part.startswith('.') for part in relative.parts)
                or path.name in inputs or path.suffix.lower() not in ALLOWED_SUFFIXES
                or str(path) in frozen or not path.is_file()):
            continue
        # Symlinks are only accepted after this module's completed-record archive.
        if path.is_symlink() and not path.resolve().is_relative_to(Path(art).resolve() / 'completed_records'):
            continue
        result.append(path)
    report = root / REPORT_PATH
    if report.exists() and not report.is_symlink():
        result.append(report)
    return result


def export_large(path, root, out, art, *, limit=MAX_GIT_BYTES, chunk_bytes=EXPORT_CHUNK_BYTES):
    """Independent gzip byte chunks, verified by full ordered reconstruction."""
    if not 0 < chunk_bytes < limit - 100_000:
        raise ValueError('Export chunk must leave room for gzip overhead')
    raw_sha, raw_bytes = sha(path), path.stat().st_size
    relative = path.relative_to(out)
    export_dir = out / 'exports' / (re.sub(r'[^A-Za-z0-9_.-]', '_', str(relative)) + '.' + raw_sha[:16])
    export_dir.mkdir(parents=True, exist_ok=True)
    index_path = export_dir / 'index.json'
    if index_path.exists():
        index = json.loads(index_path.read_text())
        if index['raw_sha256'] != raw_sha or index['raw_bytes'] != raw_bytes:
            raise ValueError('Prior export has a different raw identity')
    else:
        parts, offset = [], 0
        with path.open('rb') as source:
            while True:
                block = source.read(chunk_bytes)
                if not block:
                    break
                target = export_dir / f'part-{len(parts)+1:05d}.gz'
                data = gzip.compress(block, compresslevel=6, mtime=0)
                if len(data) >= limit:
                    raise ValueError('Compressed export exceeds git size ceiling')
                if target.exists() and target.read_bytes() != data:
                    raise ValueError('Prior export chunk differs')
                if not target.exists():
                    with target.open('xb') as stream:
                        stream.write(data)
                parts.append(dict(path=str(target.relative_to(root)), sha256=sha(target), bytes=len(data),
                    raw_sha256=hashlib.sha256(block).hexdigest(), raw_bytes=len(block), offset=offset))
                offset += len(block)
        index = dict(experiment='T064', original_path=str(path.relative_to(root)), raw_sha256=raw_sha,
            raw_bytes=raw_bytes, format='independent gzip byte chunks; decompress in order and concatenate', parts=parts)
        save(index_path, index)
    reconstructed, length = hashlib.sha256(), 0
    for part in index['parts']:
        target = root / part['path']
        if sha(target) != part['sha256'] or target.stat().st_size >= limit:
            raise ValueError('Export part changed or oversized')
        data = gzip.decompress(target.read_bytes())
        if hashlib.sha256(data).hexdigest() != part['raw_sha256'] or len(data) != part['raw_bytes']:
            raise ValueError('Export raw chunk differs')
        reconstructed.update(data)
        length += len(data)
    if reconstructed.hexdigest() != raw_sha or length != raw_bytes:
        raise ValueError('Export failed complete raw reconstruction')
    archive = art / 'completed_records' / relative
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        if sha(archive) != raw_sha:
            raise ValueError('Completed-record archive differs')
    else:
        temporary = archive.with_name(archive.name + f'.{os.getpid()}.tmp')
        try:
            shutil.copyfile(path, temporary)
            if sha(temporary) != raw_sha:
                raise ValueError('Completed-record archive copy differs')
            os.link(temporary, archive)
        finally:
            temporary.unlink(missing_ok=True)
    if not path.is_symlink():
        replacement = path.with_name(path.name + f'.{os.getpid()}.symlink')
        try:
            replacement.symlink_to(archive)
            os.replace(replacement, path)
        finally:
            replacement.unlink(missing_ok=True)
    return dict(original_path=str(path.relative_to(root)), archived_path=str(archive), raw_sha256=raw_sha,
        raw_bytes=raw_bytes, reconstruction_verified=True, index_path=str(index_path.relative_to(root)),
        stage_paths=[str(index_path.relative_to(root))] + [p['path'] for p in index['parts']])


def frozen_code_issues(root, plan):
    manifest = plan.get('manifest', {})
    files = list((root / 'src/t064').rglob('*.py'))
    launcher = root / 'scripts/t064_launch.sh'
    if launcher.exists():
        files.append(launcher)
    return [str(path.relative_to(root)) for path in files
            if str(path) not in manifest or sha(path) != manifest[str(path)]]


def checkpoint(root, plan, stage_paths, metadata, *, push=True):
    """Commit a private index, while holding the real index lock at branch CAS."""
    if git(root, 'diff', '--cached', '--name-only', '-z').stdout:
        return dict(status='pending', reason='existing_staged_changes_preserved')
    drift = frozen_code_issues(root, plan)
    if drift:
        return dict(status='pending', reason='T064_code_differs_from_frozen_manifest', paths=drift)
    branch = git(root, 'symbolic-ref', '--quiet', 'HEAD', check=False)
    if branch.returncode:
        return dict(status='pending', reason='detached_HEAD')
    reference, head = branch.stdout.decode().strip(), git(root, 'rev-parse', 'HEAD').stdout.decode().strip()
    index_path = Path(git(root, 'rev-parse', '--git-path', 'index').stdout.decode().strip())
    if not index_path.is_absolute():
        index_path = root / index_path
    with tempfile.TemporaryDirectory(prefix='t064-checkpoint-') as temporary:
        private_index = Path(temporary) / 'index'
        env = dict(os.environ, GIT_INDEX_FILE=str(private_index))
        git(root, 'read-tree', head, env=env)
        for path in stage_paths:
            git(root, 'add', '--', path, env=env)
        for relative, transform in metadata.items():
            base = git(root, 'show', head + ':' + relative, check=False)
            if base.returncode:
                return dict(status='pending', reason='shared_metadata_not_in_HEAD', path=relative)
            content = transform(base.stdout.decode()).encode()
            blob = git(root, 'hash-object', '-w', '--stdin', data=content).stdout.decode().strip()
            mode = git(root, 'ls-tree', head, '--', relative).stdout.decode().split()[0]
            git(root, 'update-index', '--add', '--cacheinfo', mode + ',' + blob + ',' + relative, env=env)
        changed = git(root, 'diff', '--cached', '--name-only', '-z', env=env).stdout.decode().split('\0')
        changed = [p for p in changed if p]
        allowed = set(stage_paths) | set(metadata)
        if not set(changed) <= allowed:
            raise ValueError('Private checkpoint index contains an out-of-scope path')
        if not changed:
            return dict(status='unchanged', head=head)
        tree = git(root, 'write-tree', env=env).stdout.decode().strip()
        lock_path = index_path.with_name(index_path.name + '.lock')
        try:
            descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        except FileExistsError:
            return dict(status='pending', reason='git_index_is_locked')
        committed = None
        try:
            if git(root, 'diff', '--cached', '--name-only', '-z').stdout:
                return dict(status='pending', reason='concurrent_staged_changes_preserved')
            if git(root, 'rev-parse', 'HEAD').stdout.decode().strip() != head:
                return dict(status='pending', reason='HEAD_changed_during_checkpoint')
            current_reference = git(root, 'symbolic-ref', '--quiet', 'HEAD', check=False)
            if current_reference.returncode or current_reference.stdout.decode().strip() != reference:
                return dict(status='pending', reason='branch_changed_during_checkpoint')
            committed = git(root, 'commit-tree', tree, '-p', head,
                data=b'T064: settle full official-agent reproduction outputs\n').stdout.decode().strip()
            # The real index has no staged edits. Its new tree preserves every
            # unrelated HEAD blob; dirty worktree files are never copied in.
            with os.fdopen(descriptor, 'wb') as stream:
                descriptor = None
                stream.write(private_index.read_bytes())
                stream.flush()
                os.fsync(stream.fileno())
            git(root, 'update-ref', reference, committed, head)
            os.replace(lock_path, index_path)
        finally:
            if descriptor is not None:
                os.close(descriptor)
            lock_path.unlink(missing_ok=True)
    result = dict(status='committed', commit=committed, parent=head, paths=changed, push_status='disabled')
    if push:
        branch_name = reference.removeprefix('refs/heads/')
        remote = git(root, 'config', '--get', 'branch.' + branch_name + '.remote', check=False).stdout.decode().strip()
        target = git(root, 'config', '--get', 'branch.' + branch_name + '.merge', check=False).stdout.decode().strip()
        if not remote or not target.startswith('refs/heads/'):
            result.update(push_status='pending', push_reason='No_explicit_upstream')
        else:
            pushed = git(root, 'push', remote, committed + ':' + target, check=False)
            result.update(push_status='pushed' if pushed.returncode == 0 else 'pending',
                          push_exit_code=pushed.returncode)
    return result


def closeout(plan, ph, summary, judge_status, generation_error, *, root=ROOT, out=OUT, art=ART,
             allow_checkpoint=True, allow_push=True, max_git_bytes=MAX_GIT_BYTES):
    """Settle facts, export large records, then attempt only a scoped checkpoint."""
    root, out, art = Path(root), Path(out), Path(art)
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.closeout.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        facts = settlement(plan, ph, summary, judge_status, generation_error)
        date = datetime.now().astimezone().date().isoformat()
        report = root / REPORT_PATH
        receipt = dict(experiment='T064', plan_sha256=ph, unix=time.time(), **{k:v for k,v in facts.items() if k != 'plan_sha256'},
                       metadata={}, exports=[], checkpoint=dict(status='pending'), errors=[])
        transforms = {str(STATUS_PATH): lambda text: status_text(text, facts, date),
                      str(DIRECTIVES_PATH): lambda text: directives_text(text, facts, date)}
        try:
            receipt['workflow_wall_seconds'] = complete_timing(out, report, summary, ph)
        except Exception as exc:
            receipt['errors'].append(dict(step='durable_timing', error_type=type(exc).__name__, message=str(exc)))
        for relative, transform in transforms.items():
            path = root / relative
            try:
                before = path.read_text()
                atomic_text(path, before, transform(before))
                receipt['metadata'][relative] = dict(updated=True, sha256=sha(path))
            except Exception as exc:
                receipt['metadata'][relative] = dict(updated=False, error_type=type(exc).__name__, message=str(exc))
        candidates = output_candidates(root, out, plan, art)
        stage_paths = []
        for path in candidates:
            try:
                if path.stat().st_size >= max_git_bytes:
                    if not path.is_relative_to(out):
                        raise ValueError('Oversized report retained locally; not relocated outside OUT')
                    exported = export_large(path, root, out, art, limit=max_git_bytes,
                        chunk_bytes=min(EXPORT_CHUNK_BYTES, max_git_bytes - 100_001))
                    receipt['exports'].append(exported)
                    stage_paths.extend(exported['stage_paths'])
                    stage_paths.append(str(path.relative_to(root)))
                else:
                    stage_paths.append(str(path.relative_to(root)))
            except Exception as exc:
                receipt['errors'].append(dict(step='export', path=str(path.relative_to(root)),
                    error_type=type(exc).__name__, message=str(exc)))
        record = out / 'closeout.json'
        save(record, receipt)
        stage_paths.append(str(record.relative_to(root)))
        config = plan.get('closeout', {})
        if allow_checkpoint and config.get('auto_checkpoint', True) and not receipt['errors'] and all(r['updated'] for r in receipt['metadata'].values()):
            try:
                receipt['checkpoint'] = checkpoint(root, plan, sorted(set(stage_paths)), transforms,
                    push=allow_push and config.get('auto_push', True))
            except Exception as exc:
                receipt['checkpoint'] = dict(status='pending', reason='checkpoint_error', error_type=type(exc).__name__, message=str(exc))
        else:
            receipt['checkpoint'] = dict(status='pending', reason='disabled_or_prior_closeout_step_incomplete')
        receipt['checkpoint_receipt_note'] = 'This final local receipt is updated after the checkpoint attempt; a committed snapshot contains the pre-commit intent, so no self-referential commit SHA is claimed.'
        save(record, receipt)
        return receipt
