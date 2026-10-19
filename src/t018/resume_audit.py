"""Offline preservation and cumulative resource audit after owned service shutdown."""
import hashlib
import json
import os
import socket
import subprocess
from src.t018.study import ROOT,OUT,read,write
from src.t018.runtime import owned
from src.t018.runtime import proc
from pathlib import Path
from src.t018.active_time import active_seconds


def main():
    base='2e5e86ec2668749cfc66b0299a843918895af305';checks={}
    journals=['requests.jsonl','generation_requests.jsonl','stage_budget.jsonl','server_sessions.jsonl']
    fixed=['scores/legacy.jsonl','scores/official.jsonl','scores/docmemo.jsonl',
           'inputs/legacy.jsonl','inputs/official.jsonl','inputs/docmemo.jsonl','manifest.jsonl']
    for relative in journals+fixed:
        path=OUT/relative;old=subprocess.check_output(['git','show',f'{base}:{path.relative_to(ROOT)}'],cwd=ROOT)
        current=path.read_bytes()
        assert current.startswith(old) if relative in journals else current==old
        checks[relative]=dict(original_bytes=len(old),original_sha256=hashlib.sha256(old).hexdigest(),
            original_preserved=True,append_only=relative in journals)
    sessions=sorted(read(OUT/'server_sessions.jsonl'),key=lambda r:r['launched_unix'])
    assert all(a['stopped_unix']<=b['launched_unix'] for a,b in zip(sessions,sessions[1:]))
    seconds=sum(r['occupied_seconds'] for r in sessions);assert seconds<=21600
    assert not owned(read(OUT/'server.json'))
    groups={r['pgid'] for r in sessions};live=[]
    for path in Path('/proc').iterdir():
        if path.name.isdigit():
            try:
                if os.getpgid(int(path.name)) not in groups:continue
            except ProcessLookupError:continue
            info=proc(int(path.name))
            if info and info['pgid'] in groups:live.append(int(path.name))
    assert not live,'Owned process group still has live members'
    with socket.socket() as s:assert s.connect_ex(('127.0.0.1',8041))!=0
    active=active_seconds();assert active<43200
    write(OUT/'resume_retention_audit.json',dict(passed=True,baseline_commit=base,
        original_preservation=checks,own_service_sessions=len(sessions),
        gpu_ids_used_sequentially=sorted({s['gpu'] for s in sessions}),
        maximum_concurrent_own_gpus=1,no_overlapping_own_service_intervals=True,
        own_service_seconds=seconds,service_limit_seconds=21600,
        active_seconds_as_of_audit=active,active_limit_seconds=43200,
        own_server_stopped=True,live_owned_process_group_members=live,
        port8041_closed=True,model_requests=0))
    print(json.dumps(read(OUT/'resume_retention_audit.json'),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
