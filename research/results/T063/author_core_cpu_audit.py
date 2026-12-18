#!/usr/bin/env python3
"""Independent image/tool contract audit of pinned, unmodified InSight core.

CPU only: synthetic in-memory images, no processor/model/tokenizer/client,
no private labels. This is execution-contract verification, not QA quality.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image
import yaml

ROOT = Path('/home/yzx/doct/artifacts/literature/T063_audit/InSight-doc')
OUT = Path(__file__).resolve().parent
COMMIT = '25c630fc1f73eca54fec0b25d0c95b48edbfd822'


def main():
    actual = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    if actual != COMMIT:
        raise ValueError('Author commit differs')
    sys.path.insert(0,str(ROOT))
    from insight_agent_core.insight_qwen_agent import (CoreAgentData, InSightQwenAgentConfig, InSightQwenAgentRunner)
    from insight_agent_core.runtime import CoreFunctionCall
    from insight_agent_core.prompt_length import available_new_tokens, prompt_fits_context

    config_path = ROOT/'insight_agent_core/configs/insight_qwen_agent_core_zoom_factor2_area3500_rescale025.yaml'
    author = yaml.safe_load(config_path.read_text())
    config = InSightQwenAgentConfig(prompt_length=32768,response_length=16384,
        max_user_turns=author['turns']['max_user_turns'],
        max_assistant_turns=author['turns']['max_assistant_turns'],
        max_parallel_calls=author['tools']['max_parallel_calls'],
        tool_schemas=[{'name':'image_zoom_in_tool'}],tool_parser_name=author['tools']['tool_parser'],
        **author['images'])
    runner = InSightQwenAgentRunner(config=config,runtime=None)
    image = Image.new('RGB',(2000,1200))
    image.putdata([(x%251,y%241,(x+y)%239) for y in range(1200) for x in range(2000)])
    second = Image.new('RGB',(800,1600),'green')
    raw = [{'role':'user','content':[{'type':'image','image':image},
           {'type':'image','image':second},{'type':'text','text':'QUESTION_SENTINEL'}]}]
    aligned, originals, presented, rescale, metadata = runner.build_presented_prompt(copy.deepcopy(raw))
    checks=[]
    def check(name,ok,**detail):
        checks.append(dict(name=name,passed=bool(ok),**detail))
        if not ok: raise AssertionError(name)
    check('initial_rescale_025',rescale==.25,rescale=rescale)
    check('all_images_preserved_in_order',len(originals)==2 and
          [p.source_original_img_idx for p in presented]==[0,1])
    check('initial_dimensions', [p.display_size for p in presented]==[(500,300),(200,400)],
          actual=[list(p.display_size) for p in presented])
    texts=[i['text'] for i in aligned[0]['content'] if i.get('type')=='text']
    check('physical_order_and_question_retained',texts==['Image 0:','\n---\n','Image 1:','QUESTION_SENTINEL'],actual=texts)
    state=CoreAgentData(messages=aligned,image_data=[],video_data=[],metrics={},request_id='cpu-contract-only',tools_kwargs={})
    state.extra_fields.update(insight_original_images=originals,insight_presented_images=presented)
    tool=CoreFunctionCall(name='image_zoom_in_tool',arguments=json.dumps(dict(img_idx=0,label='region',bbox_2d=[250,200,750,800])))
    first=runner.call_insight_zoom_tool(tool,state)
    p=first.presented_images[0]
    check('crop_from_original_geometry',p.bbox_on_original==(500,240,1500,960),actual=list(p.bbox_on_original))
    check('crop_display_factor_two',p.display_size==(500,360),actual=list(p.display_size))
    expected=originals[0].crop((500,240,1500,960)).resize((500,360),Image.LANCZOS)
    check('crop_pixels_from_high_resolution_original',first.images[0].tobytes()==expected.tobytes())
    check('crop_provenance',first.presented_image_refs[0]['source_original_img_idx']==0 and
          first.presented_image_refs[0]['parent_presented_img_idx']==0)
    presented.extend(first.presented_images)
    nested=runner.call_insight_zoom_tool(CoreFunctionCall(name='image_zoom_in_tool',arguments=json.dumps(
           dict(img_idx=2,label='nested',bbox_2d=[0,0,1000,500]))),state)
    np=nested.presented_images[0]
    check('nested_crop_maps_to_same_original',np.source_original_img_idx==0 and
          np.bbox_on_original==(500,240,1500,600),actual=list(np.bbox_on_original))
    check('nested_display_factor_two',np.display_size==(1000,360),actual=list(np.display_size))
    expected=originals[0].crop((500,240,1500,600)).resize((1000,360),Image.LANCZOS)
    check('nested_pixels_not_recycled_low_resolution_crop',nested.images[0].tobytes()==expected.tobytes())
    invalid=runner.call_insight_zoom_tool(CoreFunctionCall(name='image_zoom_in_tool',arguments=json.dumps(
            dict(img_idx=99,label='invalid',bbox_2d=[0,0,1000,1000]))),state)
    check('invalid_index_yields_tool_error_without_image',not invalid.images and 'Invalid input image index' in invalid.text_result)
    check('context_new_token_cap',available_new_tokens(prompt_tokens=32000,max_model_len=32768,safety_margin=0)==768)
    check('context_overflow_detected',not prompt_fits_context(prompt_tokens=32000,max_model_len=32768,max_new_tokens=1000,safety_margin=0))
    files=['insight_agent_core/insight_qwen_agent.py','insight_agent_core/images.py',
           'insight_agent_core/runtime.py','insight_agent_core/standalone.py',
           'insight_agent_core/configs/insight_qwen_agent_core_zoom_factor2_area3500_rescale025.yaml']
    obj=dict(experiment='T063',type='independent_author_core_cpu_contract_audit',commit=actual,
             author_source_sha256={str(ROOT/p):hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in files},
             checks=checks,passed=all(c['passed'] for c in checks),
             script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             scope='Unmodified official image presentation, source-coordinate crop translation, nested crop provenance and budget helper execution. No model/processor/tokenizer/API/GPU or private data. Local official_runtime adapter is checked separately.',
             scientific_effectiveness='NOT_EVALUATED',model_calls=0,gpu_actions=0)
    path=OUT/'author_core_cpu_audit.json'
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'path':str(path),'passed':obj['passed'],'checks':len(checks),'model_calls':0,'gpu_actions':0}))


if __name__=='__main__': main()
