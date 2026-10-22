"""Present and append root-authored evidence reviews of fixed historical cases."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys

OUT=Path(__file__).resolve().parents[2]/'research/results/T025'
ART=Path('/home/yzx/doct/artifacts/T025')

def packet(sid):return json.loads((ART/'packets'/(sid+'.json')).read_text())
def raw(p,m,event):return next(e.get('raw_content') or '' for e in p['methods'][m]['events'] if e['event']==event)
def pdf(p,n):return json.loads(Path(p['pdf']['full_text_path']).read_text())['pages'][n-1]['text']

def append(sid,stage,subtype,reason,facts,quotes,comparison,branch,secondary=(),confidence='high',limits=(),text_exposure=()):
    p=packet(sid);a=next(v for values in json.loads((OUT/'review_assignments.json').read_text()).values() for v in values if v['sample_id']==sid)
    shard='b' if 135<=a['review_index']<=149 else 'c'
    target=OUT/f'root_reviews_{shard}_tail.jsonl'
    existing=[json.loads(l) for l in target.read_text().splitlines()] if target.exists() else []
    assert sid not in {v['sample_id'] for v in existing}
    obs=[]
    for m,event,quote,interpretation in quotes:
        source=p['methods'][m]['result_v2']['predicted_answer'] if event=='v2_terminal' else raw(p,m,event)
        assert quote and quote in source,(sid,m,quote)
        obs.append(dict(method=m,event=event,quote=quote,interpretation=interpretation))
    assert {r['method'] for r in obs}=={'sd','sdp'}
    ev=[]
    for spec in facts:
        n,fact=spec[:2];entry=dict(physical_page=n,fact=fact,verified_by='pdf_text')
        if len(spec)>2:entry.update(verified_by='rendered_image',image_path=spec[2])
        ev.append(entry)
    record={**a,'reviewer':'root','losing_method':'sd' if a['direction']=='sdp_win' else 'sdp','primary_stage':stage,'subtype':subtype,'primary_reason':reason,'secondary_stages':list(secondary),'packet_sha256':hashlib.sha256((ART/'packets'/(sid+'.json')).read_bytes()).hexdigest(),'trace_sha256':{m:p['methods'][m]['trace_sha256'] for m in ['sd','sdp']},'original_evidence':ev,'raw_observations':obs,'necessary_fact_comparison':dict(zip(['sd','sdp','outcome_relevant_difference'],comparison)),'first_behavior_difference':branch,'confidence':confidence,'limitations':['Fixed historical labels retained; observed path association does not prove a causal component effect.',*limits],'review_status':'completed'}
    if text_exposure:record['qa_text_fact_exposure']=list(text_exposure)
    with target.open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n');f.flush();os.fsync(f.fileno())
    print(sid,stage)

def show(sid):
    p=packet(sid);print('CASE',sid,p['case']['input'])
    for m in ['sd','sdp']:
        v=p['methods'][m];r=v['result_v2'];print(m,'CAND',r['candidates'][0]['candidates'],'QA',r['pages_for_qa'],'STATUS',r['execution_status'],r['final_extraction'],'FINAL',r['predicted_answer'])
        for typ in ['retrieval_raw','qa_raw']:
            value=raw(p,m,typ)
            # Exact repetitive spans are represented losslessly by unit and count.
            value=re.sub(r'(.{2,160}?)(?:\1){5,}',lambda x:'[EXACT_REPEAT unit='+repr(x.group(1))+' count='+str(len(x.group(0))//len(x.group(1)))+']',value)
            print(typ,value)

if __name__=='__main__':
    for sid in sys.argv[1:]:show(sid)
