"""Freeze the corrected historical SD environment before fresh candidate work."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path

from src.t024.prepare import OUT, ROOT, sha, save

def main():
    os.environ.update(CUDA_VISIBLE_DEVICES='',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',
                      TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4')
    from src.t024.provenance_v2 import describe
    target=OUT/'retrieval_freeze_v2.json'
    if target.exists():raise RuntimeError('Corrected retrieval freeze already exists')
    manifest=describe()  # Runtime guard and hashes; no encoder or network.
    frozen=json.loads((OUT/'retrieval_freeze.json').read_text())
    frozen.update(version='T024_retrieval_freeze_v2_docmemo_environment',
                  created_utc=datetime.now(timezone.utc).isoformat(),
                  runtime_environment=manifest['runtime_environment'],
                  discarded_preflight_encoder_queries=80,
                  correction='research/protocols/T024_environment_correction.md')
    for relative in ['src/t024/provenance_v2.py','src/t024/retrieval_refreeze.py','src/t021/run.py',
                     'research/protocols/T024_environment_correction.md']:
        path=ROOT/relative;frozen['sources'][str(path)]=sha(path)
    for path,spec in manifest['runtime_environment']['third_party_sources'].items():
        frozen['sources'][path]=spec['sha256']
    for path in [ROOT/'research/results/T021/executed_commands.jsonl',OUT/'preflight_archive.json',
                 OUT/'preflight_mpdoc/online_sessions.jsonl',OUT/'retrieval_environment_audit.json']:
        frozen['resources'][str(path)]=sha(path)
    save(target,frozen)
    print(json.dumps({'phaseA2_sha256':sha(target),'runtime':manifest['runtime_environment']['sys_executable'],
                      'model_or_judge_queries':0}))

if __name__=='__main__':main()
