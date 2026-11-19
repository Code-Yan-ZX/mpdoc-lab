#!/usr/bin/env python3
"""Independent offline T063 wire/pixel/standing/cost audit; never runs a model."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
import sys

from PIL import Image

ROOT=Path('/home/yzx/doct/mpdoc-lab')
OUT=ROOT/'research/results/T063'
ART=Path('/home/yzx/doct/artifacts/T063')
PH='1a11da8f0b2561bcf1423c054944773744b2b4deae451a113acbbfb0a97402f6'


def encoded(v):
    return json.dumps(v,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()


def digest(v):
    return hashlib.sha256(encoded(v)).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def read_spec(spec):
    data=Path(spec['path']).read_bytes()
    assert hashlib.sha256(data).hexdigest()==spec['sha256'],spec['path']
    assert 'bytes' not in spec or len(data)==spec['bytes'],spec['path']
    return json.loads(gzip.decompress(data) if data.startswith(b'\x1f\x8b') else data)


def pixel(image):
    return dict(size=list(image.size),mode=image.mode,sha256=hashlib.sha256(image.tobytes()).hexdigest())


def smart_dims(size):
    # Pinned author helper passes patch16*merge2=32 as image_patch_size;
    # pinned qwen fetch_image multiplies its own SPATIAL_MERGE_SIZE=2 again.
    w,h=size; factor=64; lo=4*factor**2; hi=16384*factor**2
    nh=max(factor,round(h/factor)*factor); nw=max(factor,round(w/factor)*factor)
    if nh*nw>hi:
        beta=math.sqrt(h*w/hi)
        nh=math.floor(h/beta/factor)*factor; nw=math.floor(w/beta/factor)*factor
    elif nh*nw<lo:
        beta=math.sqrt(lo/(h*w))
        nh=math.ceil(h*beta/factor)*factor; nw=math.ceil(w*beta/factor)*factor
    return nw,nh


def live(pid,ticks):
    try:
        f=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
        return int(f[19])==ticks and f[0]!='Z'
    except (OSError,ValueError):
        return False


def main():
    sys.path.insert(0,str(ROOT))
    from src.t053 import judge as standing
    plan=read(OUT/'plan.json'); summary=read(OUT/'summary.json')
    assert sha(OUT/'plan.json')==PH
    checks=[]
    def check(name,passed,**detail):
        checks.append(dict(name=name,passed=bool(passed),**detail))
        if not passed:
            raise AssertionError(name)
    cases=rows(plan['public_cases_path']); cb={c['sample_id']:c for c in cases}
    results=rows(OUT/'results.jsonl'); rb={(r['sample_id'],r['arm']):r for r in results}
    labels=rows(OUT/'judgments.jsonl'); lb={(l['sample_id'],l['arm']):l for l in labels}
    expected={(c['sample_id'],a) for c in cases for a in plan['arms']}
    check('all28_unique_results_and_standing_labels',len(rb)==len(results)==len(lb)==len(labels)==28
          and set(rb)==set(lb)==expected)
    events=rows(OUT/'generation_requests.jsonl')
    starts={e['request_id']:e for e in events if e['event']=='start'}
    ends={e['request_id']:e for e in events if e['event']=='end'}
    check('native118_starts_ends_unique_contiguous_all_received',
          len(starts)==len(ends)==118 and len(events)==236
          and set(starts)==set(ends)==set(range(1,119))
          and all(e['plan_sha256']==PH for e in events)
          and all(e['outcome']=='received' and e['unknown_usage'] is False for e in ends.values()))
    attempts=rows(OUT/'case_attempts.jsonl')
    check('one_attempt_per_pair_without_replay',len(attempts)==28
          and Counter((x['sample_id'],x['arm']) for x in attempts)==Counter(expected)
          and all(x['plan_sha256']==PH for x in attempts))
    expected_order=[(c['sample_id'],a) for split in ('smoke','formal') for a in plan['arms']
                    for c in cases if c['split']==split]
    check('frozen_case_and_phase_order',[(r['sample_id'],r['arm']) for r in results]==expected_order
          and [(r['sample_id'],r['arm']) for r in attempts]==expected_order)
    image_cache={}; spec_reference_checks=0
    def image_descriptor(desc):
        nonlocal spec_reference_checks
        spec_reference_checks+=1
        spec=desc['image']; key=spec['sha256']; path=Path(spec['path'])
        assert path.stem==key
        if key not in image_cache:
            assert sha(path)==key
            with Image.open(path) as im:
                im.load(); p=pixel(im)
            image_cache[key]=dict(pixel=p,bytes=path.stat().st_size,path=str(path))
        saved=image_cache[key]
        assert saved['path']==str(path) and saved['bytes']==spec['bytes']
        assert saved['pixel']['size']==[desc['width'],desc['height']] and saved['pixel']['mode']==desc['mode']
        return saved['pixel']
    def all_descriptors(v):
        if isinstance(v,dict):
            if isinstance(v.get('image'),dict) and 'sha256' in v['image'] and 'width' in v and 'height' in v:
                image_descriptor(v)
            for x in v.values(): all_descriptors(x)
        elif isinstance(v,list):
            for x in v: all_descriptors(x)
    decoded_requests={}; decoded_responses={}
    per_request=[]
    for rid,start in starts.items():
        req=read_spec(start['request']); end=ends[rid]; res=read_spec(end['response'])
        decoded_requests[rid]=req; decoded_responses[rid]=res
        assert digest(req)==start['payload_sha256']
        assert req['source_prompt_ids']==res['prompt_token_ids']
        assert end['backend_expanded_prompt_matches_source'] is True
        assert req['author_request_id']==start['author_request_id']
        assert res['request_id']==rid and isinstance(res['backend_request_id'],str)
        assert len(req['prompt_token_ids'])==start['prompt_tokens']
        assert len(req['images'])==start['images']
        assert end['usage']==dict(prompt_tokens=len(res['prompt_token_ids']),completion_tokens=len(res['output']['token_ids']))
        assert start['unix']<=end['unix'] and start['retries']==0
        assert start['unix']<plan['deadline_unix']
        p=req['sampling_params']
        assert all(p[k]==v for k,v in dict(temperature=.7,top_p=.8,top_k=20,presence_penalty=1.5,
            repetition_penalty=1.,seed=63019,logprobs=None).items())
        assert 0<p['max_tokens']<=16384 and len(res['output']['token_ids'])<=p['max_tokens']
        assert len(req['source_prompt_ids'])+p['max_tokens']<=131072
        all_descriptors(req)
        per_request.append(dict(request_id=rid,arm=start['arm'],split=start['split'],sample_id=start['sample_id'],
            prompt_tokens=len(res['prompt_token_ids']),submitted_ids=len(req['prompt_token_ids']),
            completion_tokens=len(res['output']['token_ids']),images=len(req['images']),seconds=end['seconds']))
    check('all118_raw_native_token_sampling_usage_and_image_references_match',True,
          source_expanded_prompt_matches=118,physical_image_exposures=sum(x['images'] for x in per_request))

    initial_cache={}; crops_total=0; recursive_total=0; case_reports=[]
    for result in results:
        case=cb[result['sample_id']]; n=case['n_pages']; key=(result['sample_id'],result['arm'])
        assert result['plan_sha256']==PH and result['case_sha256']==digest(case) and result['outcome_known'] is True
        artifact=read_spec(result['author_artifact']); all_descriptors(artifact)
        refs=result['presented_image_refs']; export=artifact['export_payload']
        assert refs==export['presented_image_refs']
        assert [r['source_original_img_idx'] for r in refs[:n]]==list(range(n))
        assert all(r['kind']=='initial' for r in refs[:n])
        assert export['original_images']==case['pages']
        assert result['actual_initial_rescale']==.25 and result['extra_fields']['initial_prompt_shrink_count']==0
        assert export['raw_prompt'][1]['content']==[
            *[dict(type='image',image=p) for p in case['image_paths']],dict(type='text',text=case['question'])]
        expected_pixels=[]; expected_presented=[]
        # Initial qwen_vl_utils fetch_image applies RGB conversion then its
        # default bicubic resize to factor64 from the pinned helper chain. Crops are
        # already-author-produced PILs and are appended without fetch_image.
        for i,ref in enumerate(refs[:n]):
            cachekey=(case['pdf_sha256'],i)
            assert ref['bbox_on_original']==[0,0,case['pages'][i]['width'],case['pages'][i]['height']]
            assert ref['display_size']==[max(1,round(case['pages'][i]['width']*.25)),max(1,round(case['pages'][i]['height']*.25))]
            if cachekey not in initial_cache:
                with Image.open(case['image_paths'][i]) as original:
                    shown=original.convert('RGB').resize(tuple(ref['display_size']),Image.Resampling.LANCZOS)
                fetched=shown.resize(smart_dims(shown.size))
                initial_cache[cachekey]=(pixel(shown),pixel(fetched))
            shown_hash,model_hash=initial_cache[cachekey]
            expected_presented.append(shown_hash); expected_pixels.append(model_hash)
        tool_traces=[t for tr in result['extra_fields']['turn_trace'] for t in tr.get('tool_call_traces',[])]
        crop_refs=refs[n:]
        assert len(tool_traces)==len(crop_refs)
        for ref,tool in zip(crop_refs,tool_traces):
            assert tool['ok'] and tool['name']=='image_zoom_in_tool' and tool['new_images']==1
            idx=ref['source_original_img_idx']; box=ref['bbox_on_original']; parent_idx=ref['parent_presented_img_idx']
            parent=refs[parent_idx]; parent_size=parent['display_size']; parent_box=parent['bbox_on_original']
            assert 0<=idx<n and parent['source_original_img_idx']==idx
            assert 0<=parent_idx<ref['presented_img_idx'] and ref['presented_img_idx']==len(expected_pixels)
            assert 0<=box[0]<box[2]<=case['pages'][idx]['width'] and 0<=box[1]<box[3]<=case['pages'][idx]['height']
            arg=json.loads(tool['arguments']); assert arg['img_idx']==parent_idx
            b=arg['bbox_2d']
            presented=[max(0,min(parent_size[j%2],round(float(v)*parent_size[j%2]/1000))) for j,v in enumerate(b)]
            assert presented==ref['bbox_on_presented']
            derived=[parent_box[j%2]+round(v*(parent_box[j%2+2]-parent_box[j%2])/parent_size[j%2]) for j,v in enumerate(presented)]
            assert derived==box
            dims=[presented[2]-presented[0],presented[3]-presented[1]]
            target=[max(1,round(x*2)) for x in dims]
            if target[0]*target[1]>1280**2:
                factor=math.sqrt(1280**2/(target[0]*target[1])); target=[max(1,int(x*factor)) for x in target]
            assert dims==ref['region_display_size_before_zoom'] and target==ref['display_size']
            with Image.open(case['image_paths'][idx]) as original:
                cropped=original.convert('RGB').crop(tuple(box)).resize(tuple(target),Image.Resampling.LANCZOS)
            expected_pixels.append(pixel(cropped)); expected_presented.append(pixel(cropped))
            crops_total+=1; recursive_total+=parent_idx>=n
        # Verify the raw presented thumbnails, not only model-facing images.
        initial_descriptors=[c['image'] for m in export['messages'] if m['role']=='user'
            for c in m['content'] if isinstance(c,dict) and c.get('type')=='image' and 'image' in c]
        assert len(initial_descriptors)==n
        assert [image_descriptor(d) for d in initial_descriptors]==expected_presented[:n]
        ids=result['physical_request_ids']
        assert ids==[rid for rid,s in starts.items() if (s['sample_id'],s['arm'])==key]
        assert len(ids)==len(artifact['backend_calls'])==len(result['extra_fields']['turn_trace'])
        for rid,call,tr in zip(ids,artifact['backend_calls'],result['extra_fields']['turn_trace']):
            req=decoded_requests[rid]; res=decoded_responses[rid]
            assert call['source_prompt_ids']==req['source_prompt_ids'] and call['backend_prompt_ids']==req['prompt_token_ids']
            assert call['completion_ids']==res['output']['token_ids'] and call['sampling_params']==req['sampling_params']
            assert [image_descriptor(d) for d in req['images']]==expected_pixels[:len(req['images'])]
            assert len(req['images'])==tr['image_count_before_generate']
            assert len(req['source_prompt_ids'])==tr['prompt_tokens_tokenized_before_generate']
            assert req['sampling_params']['max_tokens']==tr['turn_max_tokens']
            assert tr['turn_max_tokens']==min(16384-tr['response_tokens_total_before_generate'],131072-len(req['source_prompt_ids']))
        assert len(artifact['response_ids'])==len(artifact['response_mask'])<=16384
        assert sum(artifact['response_mask'])==sum(len(decoded_responses[rid]['output']['token_ids']) for rid in ids)
        assert len(ids)<=11 and len(crop_refs)<=10
        last=[m['content'] for m in export['messages'] if m['role']=='assistant'][-1]
        assert last==result['predicted_answer']
        case_reports.append(dict(sample_id=key[0],arm=key[1],split=case['split'],requests=len(ids),
            crops=len(crop_refs),recursive_crops=sum(r['parent_presented_img_idx']>=n for r in crop_refs),
            status=result['execution_status']))
    check('all28_public_inputs_order_response_budgets_and_original_crop_pixels_match',True,
          initial_pages_checked=len(initial_cache),crops=crops_total,recursive_crops=recursive_total,
          unique_lossless_pngs_verified=len(image_cache),descriptor_reference_checks=spec_reference_checks)

    # Replay the frozen evaluator offline against its saved HTTP body. Wrapper
    # has only create(); it cannot send a request or construct an API client.
    truth={t['sample_id']:t for t in rows(plan['truth_path'])}
    jevents=rows(OUT/'judge_requests.jsonl')
    js={x['request_id']:x for x in jevents if x['event']=='start'}
    jends={x['request_id']:x for x in jevents if x['event']=='end'}
    check('26_unique_nonretrying_standing_requests_all_received',len(js)==len(jends)==26
          and len(jevents)==52 and set(js)==set(jends)==set(range(1,27))
          and all(x['plan_sha256']==PH for x in jevents)
          and all(x['sdk_max_retries']==0 for x in js.values())
          and all(x['outcome']=='received' and x['status_code']==200 and x['unknown_usage'] is False for x in jends.values()))
    judge_by_identity={s['label']:rid for rid,s in js.items()}
    jprompt=jcompletion=0; replayed=0; overlays=[]
    for rid,start in js.items():
        req=read_spec(start['request']); body=read_spec(jends[rid]['response'])
        assert digest(req)==start['payload_sha256'] and start['label']==jends[rid]['label']
        assert req['model']=='gpt-6-luna' and req['max_tokens']==512 and req['temperature']==0
        assert body['usage']==jends[rid]['usage']
        jprompt+=body['usage']['prompt_tokens']; jcompletion+=body['usage']['completion_tokens']
    for key,label in lb.items():
        result=rb[key]; t=truth[key[0]]
        assert label['contract']==plan['judge_contract']==standing.CONTRACT
        assert label['generation_sha256']==digest(result) and label['case_sha256']==result['case_sha256']
        assert label['plan_sha256']==PH and label['predicted_answer']==result['predicted_answer']
        assert label['unresolved_judge'] is False and type(label['score']) is int
        assert label['cache_identity']==standing.cache_identity(t,result['predicted_answer'])
        if result['execution_status']=='failed':
            assert label['score']==0 and label['execution_failure'] is True
            assert label['judgment_source']=='known_execution_failure_zero' and label['judge_request_ids']==[]
            overlays.append(dict(sample_id=key[0],arm=key[1],reason='last assistant contains tool call at turn cap',
                                 last_termination=result['extra_fields']['turn_trace'][-1]['termination_reason']))
        else:
            rid=judge_by_identity[label['cache_identity']]
            req=read_spec(js[rid]['request']); body=read_spec(jends[rid]['response'])
            class Replay:
                calls=0
                def create(self,**payload):
                    self.calls+=1
                    assert payload==req
                    return standing.objectify(body)
            replay=Replay()
            raw=standing.evaluate(t,result['predicted_answer'],replay)
            assert replay.calls==1 and raw==label['raw_judgment'] and raw['score']==label['score']
            assert label['judge_request_ids']==[rid] and label['judgment_source']=='standing_evaluator'
            replayed+=1
    check('standing_exact_request_and_raw_label_replay_26_plus_two_known_overlays',replayed==26 and len(overlays)==2,
          offline_evaluator_replays=replayed,known_failure_overlays=overlays,online_calls=0)
    score_stats={}; cost_stats={}
    for split in ('smoke','formal'):
        sids=[c['sample_id'] for c in cases if c['split']==split]
        scores={a:sum(lb[sid,a]['score'] for sid in sids) for a in plan['arms']}
        deltas=[lb[sid,'insight']['score']-lb[sid,'base']['score'] for sid in sids]
        stats=dict(correct=scores,cases_per_arm=len(sids),wins=sum(d>0 for d in deltas),
                   losses=sum(d<0 for d in deltas),ties=sum(d==0 for d in deltas))
        for a in plan['arms']:
            part=[p for p in per_request if p['split']==split and p['arm']==a]
            cost=dict(requests=len(part),prompt_tokens=sum(p['prompt_tokens'] for p in part),
                completion_tokens=sum(p['completion_tokens'] for p in part),images=sum(p['images'] for p in part),
                request_seconds=sum(p['seconds'] for p in part),submitted_ids=sum(p['submitted_ids'] for p in part))
            report=summary[split]['arms'][a]
            assert report['correct']==scores[a] and report['accuracy']==scores[a]/len(sids)
            gc=report['generation_cost']
            assert gc['physical_requests']==cost['requests'] and gc['prompt_tokens']['total']==cost['prompt_tokens']
            assert gc['completion_tokens']['total']==cost['completion_tokens'] and gc['image_exposures']['total']==cost['images']
            assert gc['submitted_prompt_token_ids']['total']==cost['submitted_ids']
            assert math.isclose(gc['request_seconds_sum']['total'],cost['request_seconds'])
            cost_stats[split+'_'+a]=cost
        ps=summary[split]['insight_minus_base']
        assert all(ps[k]==stats[k] for k in ('wins','losses','ties'))
        if split=='formal':
            rng=random.Random(63019); boots=sorted(sum(rng.choice(deltas) for _ in deltas)/len(deltas)*100 for _ in range(10000))
            def q(p):
                x=(len(boots)-1)*p; lo=math.floor(x); hi=math.ceil(x)
                return boots[lo]+(boots[hi]-boots[lo])*(x-lo)
            stats['bootstrap_95ci_pp']=[q(.025),q(.975)]
            assert all(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
                       for a,b in zip(stats['bootstrap_95ci_pp'],ps['pdf_paired_bootstrap_95ci_pp']))
        score_stats[split]=stats
    check('standing_counts_paired_outcomes_costs_and_bootstrap_equal_summary',True,standing_scores=score_stats)
    total=dict(requests=len(per_request),prompt_tokens=sum(x['prompt_tokens'] for x in per_request),
        completion_tokens=sum(x['completion_tokens'] for x in per_request),
        image_exposures=sum(x['images'] for x in per_request),
        submitted_ids=sum(x['submitted_ids'] for x in per_request),request_seconds=sum(x['seconds'] for x in per_request))
    assert summary['physical_generation']['physical_requests']==total['requests']
    assert summary['physical_generation']['prompt_tokens']['total']==total['prompt_tokens']
    assert summary['physical_generation']['completion_tokens']['total']==total['completion_tokens']
    assert summary['judge_cost']['prompt_tokens']['total']==jprompt and summary['judge_cost']['completion_tokens']['total']==jcompletion
    phases=rows(OUT/'phase_receipts.jsonl'); phase_starts=rows(OUT/'phase_starts.jsonl')
    assert [(p['arm'],p['split']) for p in phases]==[(a,s) for s in ('smoke','formal') for a in plan['arms']]
    still_alive=[]; sessions=[]; low_gpu=[]
    for p,start in zip(phases,phase_starts):
        assert p['plan_sha256']==start['plan_sha256']==PH and p['owner_pid']==start['pid']
        assert p['exit_code']==0 and p['released'] and p['remaining_owned_processes']==[]
        assert p['release_checked_full_session'] and p['termination_reason']=='exited'
        for pid,tick in p['observed_processes'].items():
            if live(pid,tick): still_alive.append(int(pid))
        for proc in Path('/proc').iterdir():
            if not proc.name.isdigit(): continue
            try:
                f=(proc/'stat').read_text().rsplit(')',1)[1].split()
                if int(f[3])==p['owner_pid'] and int(f[19])>=p['start_ticks'] and f[0]!='Z': sessions.append(int(proc.name))
            except (OSError,ValueError): pass
        gpu_rows=[[float(x.strip()) for x in line.split(',')] for line in p['snapshot_after'].splitlines()]
        assigned=next(x for x in gpu_rows if x[0]==plan['engine']['gpu'])
        low_gpu.append(assigned[2]<=512 and assigned[3]==0)
    owner_seconds=sum(p['seconds'] for p in phases)
    start=read(OUT/'workflow_started.json'); complete=read(OUT/'workflow_complete.json')
    wall=complete['unix']-start['unix']
    assert owner_seconds<=plan['gpu_owner_seconds'] and all(p['seconds']<=plan['phase_seconds']+15 for p in phases)
    assert owner_seconds==summary['runtime']['owned_phase_wall_seconds']['total']
    assert wall==summary['runtime']['workflow_wall_seconds']
    check('four_owners_exited_all_observed_ticks_and_sessions_dead',not still_alive and not sessions
          and all(low_gpu),still_live_pids=still_alive,remaining_sessions=sessions,
          recorded_post_phase_gpu_idle=low_gpu,owner_seconds=owner_seconds,workflow_wall_seconds=wall,
          direct_gpu_query_performed=False)
    baseline=ROOT/'research/baselines/sd_docmemo_summary_v1.json'
    evaluator=ROOT/'evaluation/evaluate_responses.py'
    check('old9b_baseline_and_standing_evaluator_unchanged',
          sha(baseline)==plan['manifest'][str(baseline)]
          and sha(evaluator)==plan['manifest'][str(evaluator)]==standing.EVALUATOR_SHA,
          baseline_sha256=sha(baseline),evaluator_sha256=sha(evaluator))
    frozen_mismatch=[p for p,v in plan['manifest'].items() if Path(p).stat().st_size<512*1024**2 and sha(p)!=v]
    check('1814_nonweight_frozen_files_still_unchanged',not frozen_mismatch,mismatches=frozen_mismatch)
    check('mechanical_audit_complete_matches_summary_status',summary['status']=='COMPLETE'
          and len(results)==28 and len(starts)<=plan['limits']['generation_physical']
          and len(js)<=plan['max_judge_requests'])
    report=dict(schema=1,experiment='T063',type='independent_final_offline_execution_audit',
        reviewed_utc=datetime.now(timezone.utc).isoformat(),plan_sha256=PH,passed=all(c['passed'] for c in checks),
        checks=checks,standing_counts=score_stats,generation_cost=total,cost_by_split_arm=cost_stats,
        judge_cost=dict(physical_requests=len(js),prompt_tokens=jprompt,completion_tokens=jcompletion),
        owner_wall_seconds=owner_seconds,workflow_wall_seconds=wall,case_contracts=case_reports,
        image_audit=dict(unique_pngs=len(image_cache),physical_descriptor_reference_checks=spec_reference_checks,
            physical_image_exposures=total['image_exposures'],initial_pages_reconstructed=len(initial_cache),
            crops_reconstructed=crops_total,recursive_crops=recursive_total,
            note='Every reference spec is checked against verified immutable PNG bytes and decoded geometry; decoding and expected initial pixels cached by unique SHA/page. Model-facing initial resampling and high-resolution original crop pixels are reconstructed independently.'),
        artifact_sha256={str(OUT/n):sha(OUT/n) for n in ['plan.json','results.jsonl','generation_requests.jsonl',
            'judgments.jsonl','judge_requests.jsonl','phase_receipts.jsonl','summary.json']},
        audit_script_sha256=sha(__file__),model_requests=0,api_requests=0,gpu_actions=0,
        auditor_corrections=[
            dict(issue='Initial reconstruction assumed factor32; first audit stopped at model-facing initial pixel comparison.',
                resolution='Read the frozen author helper: patch16*merge2 is passed as image_patch_size=32; frozen qwen fetch_image multiplies merge2 again, making factor64. Reconstructed using this original behavior. No author/runtime/experiment file changed.',
                experimental_failure=False),
            dict(issue='Exact bootstrap-float equality differed at approximately1e-14 because the independent audit calculated sum/n*100 and original summary used100*sum/n.',
                resolution='Compare numerically equivalent CI endpoints with1e-12 tolerance. Counts, seed,10000 paired draws and substantive interval remain identical.',
                experimental_failure=False)],
        limitations=['Uses original standing scores only, including two predeclared known-execution-failure zero overlays; no independent regrading.',
            'Post-phase GPU idle evidence is read from original owner receipts; no new GPU query is made. Live /proc PID/tick/session checks were independently repeated.',
            'No large weight payload rehash; retained preflight acquisition/freeze validation.',
            'Structural crop and pixel provenance does not establish semantic evidence or causal benefit. This small historical checkpoint comparison does not test zoom versus no-zoom or complementary exploration.'])
    target=OUT/'final_audit_execution.json'
    with target.open('x') as f: f.write(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(path=str(target),passed=report['passed'],checks=len(checks),
        native_requests=118,unique_pngs=len(image_cache),crops=crops_total,standing_labels=28,
        formal=score_stats['formal'],model_requests=0,gpu_actions=0)))


if __name__=='__main__': main()
