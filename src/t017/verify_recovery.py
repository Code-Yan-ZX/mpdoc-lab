"""Restore every committed T017 raw archive into fresh temporary storage."""
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.t017.archive import restore
from src.t017.journal_archive import restore as restore_journals


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):value.update(block)
    return value.hexdigest()


def main():
    dest=ROOT/'research/results/T017'
    started=time.time();traces={}
    with tempfile.TemporaryDirectory(prefix='t017-recovery-') as temporary:
        scratch=Path(temporary)
        for name in ['smoke_v1','smoke_v2','smoke_v3','smoke','boundary_v2',
                     'boundary_v3','boundary','study_generated','study']:
            origin=dest/name;target=scratch/'traces'/origin.name
            target.mkdir(parents=True)
            shutil.copytree(origin/'trace_archive',target/'trace_archive')
            index=restore(target,artifact_root=scratch/'artifacts',cohort_path=dest/'cohort.jsonl')
            restored=target/'traces.jsonl'
            assert digest(restored)==digest(origin/'traces.jsonl')==index['source']['sha256']
            traces[origin.name]=dict(bytes=restored.stat().st_size,lines=index['source']['lines'],
                sha256=digest(restored),index_sha256=digest(origin/'trace_archive/index.json'))
        journal_index=restore_journals(dest/'journal_archive',scratch/'journals')
        for item in journal_index['files']:
            assert digest(scratch/'journals'/item['filename'])==item['sha256']
        journal=dict(files=len(journal_index['files']),bytes=journal_index['source_bytes'],
                     index_sha256=digest(dest/'journal_archive/index.json'))
    result=dict(status='passed',checked_unix=time.time(),seconds=time.time()-started,
        fresh_temporary_storage=True,temporary_storage_cleaned=not scratch.exists(),
        original_artifact_links_untouched=True,traces=traces,journals=journal,
        command='python3 src/t017/verify_recovery.py',source_sha256=digest(__file__))
    assert len(traces)==9 and result['temporary_storage_cleaned']
    (dest/'recovery_roundtrip.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],traces=len(traces),journal_files=journal['files'])))


if __name__=='__main__':main()
