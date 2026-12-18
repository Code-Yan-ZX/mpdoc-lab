"""Seal the completed implementation and score-blind cohort before any HTTP call."""
import json
import time

from .common import ART, ARMS, MODEL, OUT, PLAN, PYTHON, ROOT, SEED, save, sha


def freeze():
    if PLAN.exists():raise FileExistsError('T062 is already frozen')
    selection=json.loads((OUT/'selection.json').read_text())
    manifest=dict(selection['public_manifest'])
    paths=list((ROOT/'src/t062').glob('*.py'))+[
        ROOT/'scripts/t062_launch.sh',ROOT/'research/protocols/T062_complementary_exploration.md',
        OUT/'selection.json',ROOT/'src/t060/common.py',ROOT/'src/t057/service.py',ROOT/'src/t057/common.py',
        ROOT/'src/t053/runtime.py',ROOT/'src/t053/judge.py',ROOT/'src/t059/judge.py',
        ROOT/'evaluation/evaluate_responses.py',ROOT/'research/baselines/sd_docmemo_summary_v1.json']
    for p in paths:manifest[str(p)]=sha(p)
    now=time.time()
    plan=dict(experiment='T062',schema=1,seed=SEED,arms=list(ARMS),created_unix=now,
        deadline_unix=now+4*3600,judge_deadline_unix=now+5*3600,
        public_cases_path=selection['public_cases_path'],truth_path=selection['truth_path'],
        manifest=manifest,private_manifest=selection['private_manifest'],
        endpoint='http://127.0.0.1:8062/v1',model_alias='docmemo-model',max_judge_requests=100,
        limits=dict(generation_http=500,max_tokens=2048,max_images=8,image_long_edge=1344,
                    calls_per_arm_case=7,workers=4),service_seconds=2*3600,startup_seconds=1800,
        services={'reader':dict(gpu=2,port=8062,model_alias='docmemo-model',model_path=MODEL,python=PYTHON,
            max_model_len=32768,memory=.60,max_num_seqs=8,max_num_batched_tokens=4096,max_images=8,
            cuda_home='/usr/local/cuda-12.9',dependencies_path='/home/yzx/doct/artifacts/T057/extractor_deps',
            flashinfer_workspace_base=str(ART/'compiler'),verification_path='/home/yzx/doct/artifacts/T057/reader_verification.json')})
    save(PLAN,plan)
    print(json.dumps(dict(plan_sha256=sha(PLAN),files=len(manifest))))


if __name__=='__main__':freeze()
