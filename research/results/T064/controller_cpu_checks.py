"""No-GPU checks for finite queuing, full-denominator gating and owned expiry."""
from __future__ import annotations

from contextlib import ExitStack
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from unittest.mock import patch

from src.t064 import workflow as w
from src.t064 import watchdog as g
from src.t064.common import append, digest, save
from src.t053.runtime import process_start_ticks


def main():
    checks = []
    with tempfile.TemporaryDirectory(prefix='t064-controller-') as directory:
        out = Path(directory)
        now = [100.]
        plan = dict(created_unix=100, deadline_unix=100+72*3600, arms=['base', 'insight'],
            engine=dict(gpu_memory_utilization=.8), resource_policy=dict(eligible_gpus=[0, 1, 2],
            reserve_mib=3072, max_utilization_percent=5, stable_idle_seconds=60,
            initial_queue_seconds=24*3600, poll_seconds=15))
        with ExitStack() as stack:
            stack.enter_context(patch.object(w, 'OUT', out))
            stack.enter_context(patch.object(w.time, 'time', lambda: now[0]))
            stack.enter_context(patch.object(w.time, 'sleep', lambda seconds: now.__setitem__(0, now[0]+seconds)))
            stack.enter_context(patch.object(w, 'snapshot', lambda: '0, 49140, 10000, 100\n1, 49140, 0, 0\n2, 49140, 0, 0\n'))
            assert w.queue_gpu(plan, 'ph', 'base', 'interface') == 1
            assert now[0] == 160
        checks.append('Only an eligible idle GPU after 60 continuous seconds; busy GPU never selected')
        with patch.object(w, 'OUT', out), patch.object(w.time, 'time', lambda: 100+24*3600+1):
            try:
                w.queue_gpu(plan, 'ph', 'base', 'interface')
            except TimeoutError:
                pass
            else:
                raise AssertionError('Expired queue must stop before a launch')
        checks.append('Initial queue expiry is finite and sends no model request')
        cases = [dict(sample_id=f'x{i}', doc_id='pdf', pdf_sha256='pdfsha', n_pages=1,
            pages=[dict(width=20, height=30)], split='formal') for i in range(3)]
        public = out/'public.jsonl'
        for c in cases:
            append(public, c)
        gate_plan = dict(plan, public_cases_path=str(public), interface_ids=[c['sample_id'] for c in cases])
        for c in cases:
            for arm in plan['arms']:
                append(out/'results.jsonl', dict(sample_id=c['sample_id'], arm=arm,
                    plan_sha256='ph', case_sha256=digest(c), outcome_known=True,
                    execution_status='success', presented_image_refs=[dict(kind='initial',
                    source_original_img_idx=0, bbox_on_original=[0, 0, 20, 30])]))
        with patch.object(w, 'OUT', out):
            gate = w.interface_gate(gate_plan, 'ph')
            assert gate['passed'] and len(gate['checks']) == 6
        checks.append('Three interface cases per arm are recognized as formal, with full page/source binding')
        records = [json.loads(x) for x in (out/'results.jsonl').read_text().splitlines()]
        records[0]['outcome_known'] = False
        (out/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        with patch.object(w, 'OUT', out):
            assert not w.interface_gate(gate_plan, 'ph')['passed']
        checks.append('One unknown interface result prevents full-cohort authorization')
        records[0]['outcome_known'] = True
        records[0]['presented_image_refs'][0]['bbox_on_original'] = [0, 0, 21, 30]
        (out/'results.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
        with patch.object(w, 'OUT', out):
            assert not w.interface_gate(gate_plan, 'ph')['passed']
        checks.append('A crop outside its physical source prevents interface authorization')
        child = subprocess.Popen(['sleep', '60'], start_new_session=True)
        sentinel = subprocess.Popen(['sleep', '60'], start_new_session=True)
        try:
            ticks = process_start_ticks(child.pid)
            with patch.object(g, 'OUT', out):
                g.guard(child.pid, ticks, os.getpid(), process_start_ticks(os.getpid()),
                    time.time()-1, 'cpu_guard', 'ph')
            child.wait(timeout=5)
            assert sentinel.poll() is None
            receipt = json.loads((out/'watchdog_receipts/cpu_guard.json').read_text())
            assert receipt['released'] and receipt['reason'] == 'frozen_owner_deadline'
        finally:
            for p in (child, sentinel):
                if p.poll() is None:
                    p.terminate()
                p.wait(timeout=5)
        checks.append('Independent expiry releases only its own session; separate sentinel stays alive')
    record = dict(experiment='T064', status='PASS', checks=checks, model_calls=0,
                  judge_calls=0, gpu_queries=0, unix=time.time())
    save(w.OUT/'controller_cpu_checks.json', record)
    print(json.dumps(record, ensure_ascii=False))


if __name__ == '__main__':
    main()
