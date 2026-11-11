#!/usr/bin/env python3
"""Offline T059 closeout audit. Reads experiment state; never calls a service.

Run only after controller completion: python scripts/t059_closeout_audit.py --out /tmp/t059_audit.json
The output is separate from experiment results. Missing/in-flight evidence is INCOMPLETE;
contradictory or altered evidence is FAIL. No score is inferred from a failed request.
"""
from __future__ import annotations
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.t053 import judge as standing
from src.t053.runtime import process_start_ticks, sha
from src.t059 import source, study

OUT=ROOT/'research/results/T059'
ART=Path('/home/yzx/doct/artifacts/T059')
OLD=ROOT/'research/results/T057'
TRUTH=Path('/home/yzx/doct/artifacts/T057/private/private_truth.jsonl')
PLAN=OUT/'plan.json'

class Incomplete(Exception): pass
class Failure(Exception): pass

def need(value, message):
    if not value: raise Failure(message)

def required(path):
    path=Path(path)
    if not path.is_file(): raise Incomplete('Missing '+str(path))
    return path

def load(path): return json.loads(required(path).read_text())

def jsonl(path):
    required(path)
    return standing.rows(path)

def index(items,key):
    d={}
    for item in items:
        k=key(item)
        need(k not in d,'Duplicate identity '+str(k))
        d[k]=item
    return d

def verify_spec(spec, compressed=False):
    need(isinstance(spec,dict) and 'path' in spec and 'sha256' in spec,'Missing wire spec')
    path=required(spec['path'])
    need(sha(path)==spec['sha256'],'Changed wire '+str(path))
    data=path.read_bytes()
    return standing.strict_json(gzip.decompress(data) if compressed else data)

def pair_journal(path, ph):
    events=jsonl(path); starts={};ends={}
    for e in events:
        need(e.get('plan_sha256')==ph,'Foreign plan in '+str(path))
        target=starts if e.get('event')=='start' else ends if e.get('event')=='end' else None
        need(target is not None and 'request_id' in e,'Invalid event in '+str(path))
        rid=e['request_id'];need(rid not in target,'Duplicate event '+str(rid));target[rid]=e
    if set(starts)!=set(ends): raise Incomplete('Unpaired calls in '+str(path))
    for rid,s in starts.items():
        e=ends[rid]
        for field in ('label','sample_id','split','arm','stage'):
            if field in s or field in e: need(s.get(field)==e.get(field),'Event identity mismatch '+str(rid)+' '+field)
        if 'payload_sha256' in e:
            need(s.get('payload_sha256')==e['payload_sha256'],'Event payload mismatch '+str(rid))
        if e.get('outcome')!='received': raise Incomplete('Unresolved call '+str(rid))
        need(e.get('status_code')==200,'Non-200 received call '+str(rid))
    return starts,ends

def costs(pairs):
    result={'physical_requests':len(pairs)}
    for field in ('prompt_tokens','completion_tokens','total_tokens'):
        vals=[(e.get('usage') or {}).get(field) for _,e in pairs]
        valid=[x for x in vals if type(x) is int and x>=0]
        result[field]=sum(valid) if len(vals)==len(valid) else None
        result[field+'_known_subtotal']=sum(valid)
        result[field+'_unknown_requests']=len(vals)-len(valid)
    seconds=[e.get('seconds') for _,e in pairs]
    valid=[x for x in seconds if type(x) in (int,float) and x>=0]
    result['http_seconds']=sum(valid) if len(valid)==len(seconds) else None
    result['http_seconds_known_subtotal']=sum(valid)
    pixel=[]
    for s,_ in pairs:
        images=s.get('images')
        if not isinstance(images,list) or any(type(i.get('pixels')) is not int for i in images):pixel.append(None)
        else:pixel.append(sum(i['pixels'] for i in images))
    result['image_pixels']=sum(pixel) if all(x is not None for x in pixel) else None
    return result

def alive_same(pid,ticks):
    try:
        if process_start_ticks(int(pid)) != ticks:return False
        stat=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()[0]
        return stat!='Z'
    except (FileNotFoundError,ProcessLookupError):return False

def port_listening(port):
    lines=[]
    for p in (Path('/proc/net/tcp'),Path('/proc/net/tcp6')):
        if not p.exists():continue
        for line in p.read_text().splitlines()[1:]:
            bits=line.split()
            if int(bits[1].rsplit(':',1)[1],16)==port and bits[3]=='0A': lines.append({'table':p.name,'inode':bits[9]})
    return lines

def do_audit():
    plan=load(PLAN); ph=sha(PLAN)
    need(plan.get('experiment')=='T059','Wrong experiment')
    for section in ('manifest','private_manifest'):
        mapping=plan.get(section)
        need(isinstance(mapping,dict) and mapping,'Missing '+section)
        for name,expected in mapping.items():
            path=required(name);need(path.is_absolute() and sha(path)==expected,'Frozen file changed '+name)
    controller=load(OUT/'controller_state.json')
    need(controller.get('plan_sha256')==ph,'Controller plan mismatch')
    need(controller.get('controller_sha256')==sha(ROOT/'scripts/t059_controller.py'),'Controller SHA changed')
    if controller.get('stage')!='complete': raise Incomplete('Controller stage is '+str(controller.get('stage')))
    done=controller.get('completed_commands',[])
    need([(x.get('stage'),x.get('exit_code')) for x in done]==[(x,0) for x in ('interface','interface_gate','formal','judge','analyze')],
         'Controller stage records differ')
    release=load(ART/'services/reader/server_released.json')
    need(release.get('plan_sha256')==ph and release.get('launched') is True and release.get('released') is True,
         'Service not safely released')
    need(not release.get('cleanup_pending_pids'),'Owned service cleanup pending')
    owned=release.get('observed_owned_processes')
    need(isinstance(owned,dict) and str(release.get('pid')) in owned,'Missing service process identities')
    live=[pid for pid,ticks in owned.items() if alive_same(pid,ticks)]
    need(not live,'Owned processes still alive '+str(live))
    listeners=port_listening(plan['service']['port'])
    # A later foreign listener is reported, never killed or assumed to be ours.

    allids=plan['samples']['interface']+plan['samples']['formal']
    need(len(allids)==26 and len(set(allids))==26 and len(plan['samples']['interface'])==2,'Frozen cohort differs')
    expected={(sid,arm) for sid in allids for arm in ('B','C','D')}
    rindex=index(jsonl(OUT/'results.jsonl'),lambda r:(r['sample_id'],r['arm']))
    lindex=index(jsonl(OUT/'judgments.jsonl'),lambda r:(r['sample_id'],r['arm']))
    if set(rindex)!=expected or set(lindex)!=expected:raise Incomplete('Missing or extra result/label identities')
    gate=load(OUT/'interface_gate.json')
    need(gate.get('plan_sha256')==ph and gate.get('passed') is True and gate.get('judge_scores_read') is False
         and gate.get('physical_http_received')==10 and gate.get('required')==5,'Interface gate identity or scope differs')
    checks=gate.get('checks'); need(isinstance(checks,list) and len(checks)==6,'Incomplete interface gate checks')
    want_interface={(sid,arm) for sid in plan['samples']['interface'] for arm in ('B','C','D')}
    need({(x.get('sample_id'),x.get('arm')) for x in checks}==want_interface,'Interface gate case identities differ')
    for check in checks:
        result=rindex[check['sample_id'],check['arm']]
        need(check.get('status')==result.get('execution_status') and check.get('final_request_id')==result.get('final_request_id'),
             'Interface gate result differs')
    need(gate.get('valid_final')==sum(x.get('status')=='success' for x in checks) and gate['valid_final']>=5,
         'Interface gate threshold differs')
    gs,ge=pair_journal(OUT/'generation_requests.jsonl',ph)
    if len(gs)!=130: raise Incomplete('Expected 130 settled generation calls')
    bystage=index(gs.values(),lambda s:(s['sample_id'],s['arm'],s['stage']))
    wanted_stages={(sid,arm,stage) for sid,arm in expected for stage in (('final',) if arm=='B' else ('plan','final'))}
    need(set(bystage)==wanted_stages,'Unexpected or missing generation stage')
    cases={sid:source.load_case(sid) for sid in allids}
    for sid,arm in sorted(expected):
        case=cases[sid]; result=rindex[sid,arm]
        need(result.get('plan_sha256')==ph and result.get('pdf_sha256')==case['pdf_sha256'] and result.get('split')==case['split'],
             'Result identity mismatch '+sid+'/'+arm)
        selected=None
        for stage in (('final',) if arm=='B' else ('plan','final')):
            start=bystage[sid,arm,stage]; end=ge[start['request_id']]
            payload=verify_spec(start['request'],True);body=verify_spec(end['response'])
            need(study.digest(payload)==start['payload_sha256'],'Payload digest mismatch '+sid+'/'+arm+'/'+stage)
            need(study.checked_http(body,end)==body,'Response contract mismatch')
            need(end.get('usage')==body.get('usage'),'Recorded usage mismatch')
            actual_finish=[x.get('finish_reason') for x in body.get('choices',[])]
            need(end.get('finish_reasons')==actual_finish,'Finish reason mismatch')
            parts=[p for m in payload['messages'] if isinstance(m.get('content'),list) for p in m['content']]
            need(study.image_inventory(parts)==start.get('images'),'Recorded image inventory mismatch')
            if stage=='plan':
                expected_payload=study.planner_payload(case,plan,arm)
                need(payload==expected_payload,'Planner payload mismatch '+sid+'/'+arm)
                selected=study.choose_page(body,case['page_pool']);selected['request_id']=start['request_id']
                need(result.get('selection')==selected,'Planner selection mismatch '+sid+'/'+arm)
            else:
                need(payload==study.adjudication_payload(case,plan,arm,selected),'Final payload or selected page mismatch '+sid+'/'+arm)
                expected_result=study.final_result(case,arm,body,end,selected,ph)
                need(result==expected_result,'Final response replay mismatch '+sid+'/'+arm)
                need(result.get('outcome_known') is True,'Unknown generation result')

    truth=index(jsonl(TRUTH),lambda x:x['sample_id'])
    old_results=index(jsonl(OLD/'arms/L/results.jsonl'),lambda x:x['sample_id'])
    old_labels=index((x for x in jsonl(OLD/'judgments.jsonl') if x.get('arm')=='L'),lambda x:x['sample_id'])
    oldph=sha(required(OLD/'plan.json'))
    for sid in allids:
        need(sid in truth and sid in old_results and sid in old_labels,'Missing inherited A case '+sid)
        old=old_results[sid];oldlabel=old_labels[sid]
        need(old.get('pdf_sha256')==cases[sid]['pdf_sha256'] and old.get('split')==cases[sid]['split'],
             'Inherited A identity mismatch '+sid)
        standing.validate_label(oldlabel,old,truth[sid],oldph)

    js,je=pair_journal(OUT/'judge_requests.jsonl',ph) if (OUT/'judge_requests.jsonl').exists() else ({},{})
    need(set(js)==set(range(1,len(js)+1)),'Judge physical request sequence differs')
    judge_by_identity={}
    for rid,start in js.items():
        payload=verify_spec(start['request'],True);end=je[rid]
        need(standing.digest(payload)==start['payload_sha256'],'Judge request digest differs')
        body=verify_spec(end['response']); parsed=standing.inspect_response(standing.encoded(body),end['status_code'])
        need(end.get('usage')==parsed.get('usage'),'Judge usage differs')
        identity=start['label'];need(identity not in judge_by_identity,'Repeated physical judge identity')
        judge_by_identity[identity]=(rid,payload,parsed)
    oldrefs=index(jsonl(OLD/'judgments.jsonl'),lambda x:(x['arm'],x['sample_id']))
    old_by_arm={arm:index(jsonl(OLD/'arms'/arm/'results.jsonl'),lambda x:x['sample_id']) for arm in ('A','B','L')}
    used=set(); anchor_identities=set(); cache_identities=set()
    for (sid,arm),result in rindex.items():
        label=lindex[sid,arm];case=truth[sid]
        identity=standing.cache_identity(case,result['predicted_answer'])
        expected_fields=dict(sample_id=sid,arm=arm,split=result['split'],pdf_sha256=result['pdf_sha256'],
                             plan_sha256=ph,generation_sha256=standing.digest(result),cache_identity=identity,
                             predicted_answer=result['predicted_answer'],contract=standing.CONTRACT,unresolved_judge=False)
        need(all(label.get(k)==v for k,v in expected_fields.items()),'Judge result identity mismatch '+sid+'/'+arm)
        need(type(label.get('score')) is int and label['score'] in (0,1),'Unknown or invalid label '+sid+'/'+arm)
        if result['execution_status']=='failed':
            need(result.get('known_execution_failure') is True and label.get('execution_failure') is True
                 and label.get('judgment_source')=='execution_failure_zero' and label['score']==0
                 and label.get('judge_request_ids')==[],'Invalid execution failure overlay')
            continue
        need(label.get('execution_failure') is False,'Unexpected execution failure')
        kind=label.get('judgment_source')
        if kind=='standing_evaluator':
            need(identity in judge_by_identity,'Missing physical judge request')
            rid,payload,parsed=judge_by_identity[identity];used.add(rid);anchor_identities.add(identity)
            need(label.get('judge_request_ids')==[rid],'Judge request identity differs')
            class Replay:
                def create(self,**kwargs):
                    need(standing.encoded(kwargs)==standing.encoded(payload),'Standing prompt mismatch')
                    return standing.objectify(parsed['body'])
            raw=standing.evaluate(case,result['predicted_answer'],Replay())
            need(raw==label.get('raw_judgment') and raw.get('score')==label['score']==parsed['score'],
                 'Standing evaluator replay mismatch '+sid+'/'+arm)
        elif kind=='same_answer_cache':
            ref=label.get('reference') or {}; refkey=(ref.get('arm'),ref.get('sample_id'))
            # Old and new arms B can share a name and sample id. Keep both namespaces.
            candidates=[('old',oldrefs.get(refkey)),('new',lindex.get((refkey[1],refkey[0])))]
            candidates=[(origin,parent) for origin,parent in candidates if parent is not None and parent is not label
                        and parent.get('cache_identity')==identity and parent.get('contract')==standing.CONTRACT
                        and parent.get('predicted_answer')==result['predicted_answer'] and parent.get('score')==label['score']
                        and parent.get('raw_judgment')==label.get('raw_judgment') and parent.get('unresolved_judge') is False]
            need(candidates,'Cached-reference mismatch '+sid+'/'+arm)
            for origin,parent in candidates:
                if origin=='old':
                    original=old_by_arm.get(parent['arm'],{}).get(parent['sample_id'])
                    need(original is not None and parent['sample_id'] in truth,'Missing original cached result')
                    standing.validate_label(parent,original,truth[parent['sample_id']],oldph)
                    anchor_identities.add(identity)
            cache_identities.add(identity)
            need(label.get('judge_request_ids')==[],'Cache claims extra physical request')
        else: raise Failure('Unrecognized judge source '+str(kind))
    need(used==set(js),'Unattributed physical judge request')
    need(cache_identities<=anchor_identities,'Cached judgment lacks a validated original anchor')

    old_events=jsonl(OLD/'generation_requests.jsonl')
    old_s={e['request_id']:e for e in old_events if e.get('event')=='start'}
    old_e={e['request_id']:e for e in old_events if e.get('event')=='end'}
    need(set(old_s)==set(old_e),'Historical generation ledger unpaired')
    formal=set(plan['samples']['formal'])
    old_pairs=[(s,old_e[rid]) for rid,s in old_s.items() if s.get('arm')=='L' and s.get('sample_id') in formal]
    return {'status':'PASS','plan_sha256':ph,'sample_count':26,'formal':24,'interface':2,
            'new_results':len(rindex),'new_labels':len(lindex),'generation_requests':len(gs),'judge_requests':len(js),
            'inherited_A_labels_verified':len(allids),'source_pages_checked':sum(len(c['page_pool']) for c in cases.values()),
            'service_owned_processes_verified_inactive':len(owned),'current_port_listeners':listeners,
            'cost_new_generation':{arm:costs([(s,ge[rid]) for rid,s in gs.items() if s['arm']==arm]) for arm in ('B','C','D')},
            'cost_inherited_formal_doclens':costs(old_pairs),
            'limitations':['Old A labels retain the historical standing judgment; source/reference conflicts are not regraded.',
                           'Image pixels represent transmitted image area, not GPU FLOPs or exclusive elapsed time.',
                           'A later listener on the service port may belong to another process; it is not modified.']}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    target=a.out.resolve()
    if target==ROOT or target.is_relative_to(OUT) or target.is_relative_to(OLD) or target.is_relative_to(ART):
        raise SystemExit('Audit output must not overwrite experimental results or artifacts')
    try: result=do_audit()
    except Incomplete as e:result={'status':'INCOMPLETE','reason':str(e)}
    except Exception as e:result={'status':'FAIL','reason':str(e),'error_type':type(e).__name__}
    result['audit_script_sha256']=sha(__file__);result['audited_unix']=time.time()
    target.parent.mkdir(parents=True,exist_ok=True)
    with target.open('x') as f:json.dump(result,f,sort_keys=True,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({'status':result['status'],'output':str(target)},ensure_ascii=False))
    return 0 if result['status']=='PASS' else 2

if __name__=='__main__':raise SystemExit(main())
