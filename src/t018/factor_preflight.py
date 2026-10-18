"""Zero-network CPU verification of intervention isolation and GT independence."""
import copy
import hashlib
import json
from types import SimpleNamespace
from collections import Counter

from src.t018.study import ROOT,OUT,read,write,sha
from src.t018.generate import inputs,payload_assets
from modules.step03_target_page_qa import query_llm_with_images


def capture(row,factor,arm):
    labels,assets,texts,text_meta=inputs(row,factor,arm)
    box={}
    class Capture:
        def create(self,**kwargs):
            kwargs['seed']=20261018+row['original_index'];box.update(kwargs)
            return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='<answer>dummy</answer>'))])
    query_llm_with_images(row['input']['question'],[a['base64'] for a in assets],'docmemo-model',
        Capture(),2048,str(ROOT/'prompts/doc_qa_prompt.txt'),labels,texts,row['document_summary'],
        args=SimpleNamespace(text_only=False),client_img=None)
    payload=payload_assets(box,assets)
    digest=hashlib.sha256(json.dumps(box,sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    return payload,digest,[{k:v for k,v in a.items() if k!='base64'} for a in assets]


def main():
    rows=[];checks=Counter();images={};max_chars=0
    for factor in ['P1','P2']:
        cohort=read(OUT/f'ablation/{factor}_cohort.jsonl')
        for i,row in enumerate(cohort):
            old,oh,oa=capture(row,factor,'old');new,nh,na=capture(row,factor,'new')
            assert old['max_tokens']==new['max_tokens']==2048
            assert old['temperature']==new['temperature']==.1
            assert old['top_p']==new['top_p']==.001
            assert old['extra_body']==new['extra_body']=={'repetition_penalty':1.05}
            assert old['seed']==new['seed']
            if factor=='P2':
                assert old['messages'][0]['content'][0]==new['messages'][0]['content'][0]
                assert sorted(a['sha256'] for a in oa)==sorted(a['sha256'] for a in na)
                assert [a['page'] for a in na]==row['old_pages']
                assert [a['page'] for a in oa]==sorted(row['old_pages'])
                checks['P2_exact_text_and_image_set_equal_only_order_changes']+=1
            elif row['subgroup']=='parser_unchanged_negative_control':
                assert old==new and oh==nh
                checks['P1_negative_control_byte_identical_payloads']+=1
            else:
                assert oh!=nh
                checks['P1_parser_change_changes_expected_input']+=1
            # Sentinel GT/evidence perturbation must leave all actual inputs exact.
            mutated=copy.deepcopy(row);mutated['input']['answer']='T018_UNAVAILABLE_GROUND_TRUTH_SENTINEL'
            mutated['input']['evidence_pages']=[-999999]
            mp,mh,ma=capture(mutated,factor,'new')
            assert mh==nh and mp==new
            checks['GT_and_annotation_perturbation_does_not_change_payload']+=1
            for arm,payload,digest,assets in [('old',old,oh,oa),('new',new,nh,na)]:
                rows.append(dict(factor=factor,arm=arm,sample_id=row['sample_id'],payload=payload,
                    payload_sha256=digest,assets=assets))
                for a in assets:images[a['sha256']]=a
                max_chars=max(max_chars,len(payload['messages'][0]['content'][0]['text']))
            if i%10==0:print(factor,i,flush=True)
    write(OUT/'ablation/frozen_payloads.jsonl',rows)
    write(OUT/'ablation/image_assets.jsonl',list(images.values()))
    write(OUT/'ablation/input_preflight.json',dict(passed=True,network_requests=0,model_requests=0,
        request_payloads=len(rows),checks=dict(checks),unique_png_assets=len(images),
        max_prompt_text_characters=max_chars,
        frozen_payloads_sha256=sha(OUT/'ablation/frozen_payloads.jsonl'),
        image_assets_sha256=sha(OUT/'ablation/image_assets.jsonl'),
        note='Original QA function called with capture client; inputs reconstructed, historical HTTP image payloads remain unknown.'))
    print(json.dumps(read(OUT/'ablation/input_preflight.json'),indent=2))


if __name__=='__main__':main()
