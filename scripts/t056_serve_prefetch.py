"""Explicit one-time T056 checkpoint-I/O recovery; scientific plan unchanged."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.t053 import runtime as owned
from src.t056.runtime import load_plan

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not a.execute:p.error('Explicit --execute required')
    plan,ph,out=load_plan(a.plan);art=Path('/home/yzx/doct/artifacts/T056')
    previous=art/'service_attempts/1/server_released.json'
    if not previous.exists() or (out/'generation_requests.jsonl').exists() or (out/'judge_requests.jsonl').exists():
        raise RuntimeError('Only a settled pre-QA service attempt may be recovered')
    old=json.loads(previous.read_text())
    if not old.get('launched') or (art/'server_attempt.json').exists():raise RuntimeError('No implicit/third launch')
    original_command=owned.command
    def prefetch(config):return original_command(config)+['--safetensors-load-strategy','prefetch']
    owned.command=prefetch
    owned.save(out/'startup_io_recovery_seal.json',dict(unix=time.time(),plan_sha256=ph,
        source_sha256=owned.sha(__file__),previous_release_sha256=owned.sha(previous),
        scientific_requests_before_recovery=0,checkpoint_loading='prefetch',startup_seconds=3600))
    owned.serve(owned.ServiceConfig(gpu=plan['service']['gpu'],port=plan['service']['port'],
        memory=plan['service']['memory'],startup_seconds=3600,deadline_unix=plan['service_deadline_unix']),
        art=art,out=out)

if __name__=='__main__':main()
