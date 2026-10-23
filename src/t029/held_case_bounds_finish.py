"""CPU-only partial-identification audit and lossless real-R2 packaging.

Requires the predeclared failure-triggered sealed inputs and completed separate
bounds outputs. It never invokes generation, judging, or the original complete
analyzer. Its only success state explicitly retains incomplete standing labels.
This pre-activation effective-stage revision supersedes prior source-only receipts.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys

from src.t029 import archive
from src.t029 import held_case_bounds_audit as audit

ROOT, OUT = audit.ROOT, audit.OUT


def read(path):
    try:return json.loads(Path(path).read_text())
    except(FileNotFoundError,json.JSONDecodeError):return {}


def partial_gate(output=OUT):
    output=Path(output).resolve()
    audit.need(output==OUT.resolve(),'only_separate_bounds_output')
    proof=read(output/'partial_identification_audit.json')
    audit.need(proof.get('passed')is True and proof.get('version')=='T029_independent_partial_identification_audit_effective_stage_v3'
        and proof.get('standing_complete')is False and proof.get('normal_final_audit_passed')is False
        and proof.get('source_sha256')==audit.sha(audit.__file__),'distinct_partial_audit_required_not_original_allvalid_PASS')
    audit.need(proof['frozen_stage_auditor_sha256']==audit.sha(audit.final.stage_audit.__file__)
        and 5226 in proof['known_unusable_HTTP_success_request_ids']
        and proof['effective_view_pointer']['sha256']==audit.sha(audit.final.POINTER)
        and proof['known_truncated_response_usage']['total_tokens']==1085,
        'Partial gate binds actual1045 recovery while only0095 groups remain uncertain')
    bindings=proof['bindings']
    for path,wanted in bindings.items():audit.need(audit.sha(path)==wanted,'partial_audit_input_or_output_binding_changed:'+path)
    return proof


def package(output=OUT):
    proof=partial_gate(output);base=audit.GENERATION_ROOT.resolve();output=Path(output).resolve()
    large=sorted(path for path in base.rglob('*.jsonl')if path.is_file()and not path.is_symlink()
        and 'large_jsonl'not in path.relative_to(base).parts and path.stat().st_size>=archive.MAX_GIT_BYTES)
    index_path=base/'large_jsonl/index.json';index_path.parent.mkdir(exist_ok=True)
    index=read(index_path)or dict(version='T029_lossless_line_aligned_archive_v1',part_limit_bytes=archive.PART_BYTES,
        archive_source_path='src/t029/archive.py',archive_source_sha256=audit.sha(archive.__file__),files=[])
    audit.need(index['archive_source_sha256']==audit.sha(archive.__file__),'original_lossless_archive_source_unchanged')
    existing={entry['path']:entry for entry in index['files']}
    audit.need(len(existing)==len(index['files']),'unique_lossless_archive_paths')
    for path in large:
        relative=str(path.relative_to(base))
        if relative in existing:archive.reconstruct(base,existing[relative]);continue
        location=base/'large_jsonl'/relative;entry=archive.split_jsonl(path,location)
        for part in entry['parts']:part['path']=str((location/part.pop('name')).relative_to(base))
        entry['path']=relative;index['files'].append(entry);existing[relative]=entry
        archive.save(index_path,index)
    for entry in index['files']:
        archive.reconstruct(base,entry)
        audit.need(all(part['bytes']<archive.MAX_GIT_BYTES for part in entry['parts']),'lossless_parts_within_git_limit')
    audit.need({str(path.relative_to(base))for path in large}<=set(existing),'all_real_R2_regular_large_JSONL_packaged')
    index['partial_identification_gate']=dict(path=str(output/'partial_identification_audit.json'),
        sha256=audit.sha(output/'partial_identification_audit.json'),standing_complete=False,normal_final_audit_passed=False,
        coordinator_source_sha256=audit.sha(__file__),original_root_grading_progress_modified=False,
        scope='Real R2 regular JSONL including generation and every judging view/canonical/working/null stream; exclude symlinks and archive parts. No hypothetical label rows are created.')
    archive.save(index_path,index)
    if index['files']:
        ignore_path=base/'.gitignore';ignored=ignore_path.read_text()if ignore_path.exists()else''
        for entry in index['files']:
            rule='/'+entry['path']
            if rule not in ignored.splitlines():ignored+=('\n'if ignored and not ignored.endswith('\n')else'')+rule+'\n'
        ignore_path.write_text(ignored)
    result=dict(passed=True,created_utc=datetime.now(timezone.utc).isoformat(),root_directory=str(base),
        index_path=str(index_path),index_sha256=audit.sha(index_path),indexed_files=len(index['files']),
        partial_identification_audit_sha256=audit.sha(output/'partial_identification_audit.json'),
        restore_command='python -m src.t029.archive restore --output research/results/T029_r2',
        source_sha256=audit.sha(__file__),standing_complete=False,normal_final_audit_passed=False,no_API_calls=True,
        original_score_null_and_progress_files_modified=False)
    archive.save(output/'partial_archive_packaging_audit.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--package-only',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args();output=args.output.resolve()
    audit.need(output==OUT.resolve()and args.workers>0,'declared_partial_directory_and_positive_workers')
    if not args.run:
        print(json.dumps(dict(run_enabled=False,input_seal_exists=(output/'bounds_inputs_freeze.json').exists(),
            bounds_output_exists=(output/'identification_bounds.json').exists(),API_calls=0,
            actual_scores_opened=False,standing_complete=False,normal_final_audit_passed=False)))
        return
    audit.sealed_contract(output)
    with(output/'.partial_identification_finish.lock').open('a')as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not args.package_only:
            command=[sys.executable,'-m','src.t029.held_case_bounds_audit','--output',str(output),'--run','--workers',str(args.workers)]
            code=subprocess.run(command,cwd=ROOT,stdin=subprocess.DEVNULL,check=False).returncode
            audit.need(code==0,'independent_partial_audit_failed_no_automatic_retry')
        result=package(output)
        archive.save(output/'partial_finish_state.json',dict(stage='generation_complete_partial_judgments_identification_bounds_and_archive_complete',
            created_utc=datetime.now(timezone.utc).isoformat(),standing_complete=False,normal_final_audit_passed=False,
            research_DONE_claim=False,no_API_calls=True,packaging_sha256=audit.sha(output/'partial_archive_packaging_audit.json')))
        print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
