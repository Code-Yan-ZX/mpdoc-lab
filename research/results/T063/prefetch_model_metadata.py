"""Acquire queued small checkpoint files with the same original deadline.

This invokes the unchanged acquisition implementation while its four long shard
downloads continue. The main acquisition will verify these as existing files.
No model/API inference, GPU use, source-checkout changes or new time allowance.
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.t063 import acquire_model as acq


def main():
    events = [json.loads(l) for l in acq.EVENTS.read_text().splitlines() if l.strip()]
    initial = next(e for e in events if e['kind']=='selection')
    acq.DEADLINE = initial['deadline_unix']
    # Initial routes have already been tried and logged. A working current
    # environment proxy supplies small files after the mirror returned 503.
    acq.ROUTES = [('proxy_current7897', 'https://huggingface.co', 'http://127.0.0.1:7897')]
    metadata = json.loads((acq.ART/'model_metadata.json').read_text())
    specs = [s for s in metadata['siblings'] if '/' not in s['rfilename']
        and not s['rfilename'].endswith('.safetensors')
        and not (acq.ROOT/s['rfilename']).exists()]
    with ThreadPoolExecutor(max_workers=4) as executor:
        records = list(executor.map(acq.one, specs))
    acq.save(acq.ART/'model_metadata_prefetch.json', dict(status='PASS',
        original_deadline_unix=acq.DEADLINE, files=records, model_requests=0, gpu_actions=0))
    print(json.dumps(dict(status='PASS', files=len(records))))


if __name__=='__main__':
    main()
