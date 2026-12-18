"""Offline CPU comparison of actual image tensors for every selected page."""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from src.t063.official_runtime import OfficialRunner, build_author_raw_prompt
import numpy as np
from PIL import Image
import torch

ART=Path('/home/yzx/doct/artifacts/T063')


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,
        separators=(',',':')).encode()).hexdigest()


def compare(base,trained,images):
    a=base.processor.image_processor(images=images,return_tensors='pt')
    b=trained.processor.image_processor(images=images,return_tensors='pt')
    checks=[]
    for key in sorted(set(a)|set(b)):
        av,bv=a.get(key),b.get(key)
        ok=isinstance(av,torch.Tensor) and isinstance(bv,torch.Tensor)
        ok=ok and av.dtype==bv.dtype and av.shape==bv.shape and torch.equal(av,bv)
        checks.append(dict(key=key,identical=bool(ok),
            base_shape=list(av.shape) if isinstance(av,torch.Tensor) else None,
            trained_shape=list(bv.shape) if isinstance(bv,torch.Tensor) else None,
            base_dtype=str(av.dtype) if isinstance(av,torch.Tensor) else None,
            trained_dtype=str(bv.dtype) if isinstance(bv,torch.Tensor) else None,
            base_sha256=hashlib.sha256(av.contiguous().numpy().tobytes()).hexdigest() if isinstance(av,torch.Tensor) else None,
            trained_sha256=hashlib.sha256(bv.contiguous().numpy().tobytes()).hexdigest() if isinstance(bv,torch.Tensor) else None))
    return checks


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default=str(ART/'processor_tensor_equivalence.json'))
    args=parser.parse_args()
    base=OfficialRunner('/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct')
    trained=OfficialRunner(ART/'models/InSight-doc-8B')
    cases=[json.loads(l) for l in (ART/'public_cases.jsonl').read_text().splitlines() if l.strip()]
    records=[]
    for case in cases:
        raw=build_author_raw_prompt(case)
        messages,originals,presented,scale,metadata=base.runner.build_presented_prompt(raw,training_mode=False)
        modal=asyncio.run(base.runtime.process_vision_info(messages))
        checks=compare(base,trained,modal['images'])
        record=dict(sample_id=case['sample_id'],n_pages=case['n_pages'],images=len(modal['images']),
            actual_initial_rescale=scale,outputs=checks,passed=all(c['identical'] for c in checks))
        records.append(record)
        print(json.dumps(record),flush=True)
    synthetic=[]
    for width,height in [(123,456),(456,123),(1024,1024)]:
        pixels=(np.arange(width*height*3,dtype=np.uint32).reshape(height,width,3)%256).astype('uint8')
        checks=compare(base,trained,[Image.fromarray(pixels)])
        synthetic.append(dict(width=width,height=height,outputs=checks,
            passed=all(c['identical'] for c in checks)))
    passed=(len(records)==14 and sum(r['n_pages'] for r in records)==494
        and all(r['passed'] and r['images']==r['n_pages'] for r in records)
        and all(r['passed'] for r in synthetic))
    result=dict(status='PASS' if passed else 'FAILED',model_requests=0,gpu_queries=0,
        cases=records,total_pages=sum(r['n_pages'] for r in records),
        synthetic_nonsquare_and_square=synthetic,
        base_image_processor=base.processor.image_processor.to_dict(),
        trained_image_processor=trained.processor.image_processor.to_dict(),
        base_model_path=base.model_path,trained_model_path=trained.model_path,
        public_cases_sha256=hashlib.sha256((ART/'public_cases.jsonl').read_bytes()).hexdigest(),
        source=base.source,script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    Path(args.output).write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
    print(json.dumps(dict(status=result['status'],output=args.output,total_pages=result['total_pages'])),flush=True)
    raise SystemExit(0 if passed else 1)


if __name__=='__main__':
    main()
