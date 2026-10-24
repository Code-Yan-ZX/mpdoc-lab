"""Bounded, immutable post-hoc probes. No training, grading, or T030 writes."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import copy
import inspect
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import threading
import time

from src.t030.core import (ART as OLD_ART, OUT as OLD_OUT, ROOT, MODEL, SEED,
    append, apply_output, canonical, digest, parse_json, repair_prompt, rows, save, sha,
    semantic_records)

OUT = ROOT / 'research/results/T031'
ART = OLD_ART.parent / 'T031'
ERRORS = ('mmlb-0120', 'mmlb-0214', 'mmlb-0547')
CASES = ERRORS + ('mmlb-0007', 'mmlb-0029')
ACTORS = ('base', 'intervention_data')
ACTION_PREFIX = '{"edits": ['
FORCED_PREFIX = '{"edits":[{'


def build():
    from PIL import Image
    from src.t030.synth import render_source
    cases = {r['sample_id']: r for r in rows(OLD_OUT/'case_candidates.jsonl')}
    drafts = {r['case_id']: r for r in rows(OLD_OUT/'drafts.jsonl')}
    bridge = {(r['case_id'].split(':')[0], r['variant']): r
              for r in rows(OUT/'bridge_candidates.jsonl')}
    real = {(r['case_id'], r['arm']): r for r in rows(OLD_OUT/'results.jsonl')}
    responses = {r['request_fingerprint']: r for r in rows(OLD_OUT/'generation_responses.jsonl')}
    jobs = []

    def job(sid, variant, adapter, facts, pixels=512**2, text='', prefix='', reference=False):
        case = cases[sid]; public = case['method_input']
        prompt = repair_prompt(public['question'], facts, 'patch', public['actual_qa_pages'])
        if text:
            prompt += '\nAdditional faithful source transcription (diagnostic oracle, not a draft claim):\n' + text
        request = dict(prompt=prompt, images=public['actual_qa_images'], adapter=adapter,
            max_pixels=pixels, max_tokens=1024, prefix=prefix, backend='fla',
            draft=canonical(facts), pages=public['actual_qa_pages'])
        record = dict(id=f'{sid}:{variant}:{adapter}', kind='real', case_id=case['case_id'],
            variant=variant, request=request, oracle=bool(text), forced=bool(prefix))
        if reference:
            old = real[case['case_id'], 'intervention_data:patch']
            assert not old['repair_parse_error'] and len(old['request_fingerprints']) == 1
            response = responses[old['request_fingerprints'][0]]
            assert response['finish_reason'] == 'stop' and response['completion_tokens'] < 1024
            record['reference'] = dict(response=response, result_sha256=digest(old),
                request_fingerprint=old['request_fingerprints'][0], original_max_tokens=2048)
        jobs.append(record)

    for sid in CASES:
        full = drafts[cases[sid]['case_id']]['records']
        minimal = bridge[sid, 'exact_subset']['method_input']['draft_records']
        for name, facts in (('full', full), ('minimal', minimal)):
            for pixels in (512**2, 1024**2):
                for adapter in ACTORS:
                    job(sid, name+str(int(pixels**.5)), adapter, facts, pixels,
                        reference=adapter=='intervention_data' and name=='full' and pixels==512**2)
    for sid in ERRORS:
        minimal = bridge[sid, 'exact_subset']['method_input']['draft_records']
        compact = bridge[sid, 'compact_fields']['method_input']['draft_records']
        transcript = bridge[sid, 'exact_subset']['oracle_source_text']
        assert transcript
        for adapter in ACTORS:
            job(sid, 'compact512', adapter, compact)
            job(sid, 'oracle512', adapter, minimal, text=transcript)
    for sid in CASES:
        job(sid, 'forced_full512', 'intervention_data',
            drafts[cases[sid]['case_id']]['records'], prefix=FORCED_PREFIX)

    validations = rows(OLD_OUT/'training/intervention_val.jsonl')
    original_synthetic = {(r['condition'], r['id']): r for r in rows(OLD_OUT/'synthetic_results.jsonl')}
    sources = {r['source_id']: r for r in rows(OLD_ART/'synthetic/sources.jsonl')}
    cf_sources = []
    for index in (1, 6, 12, 18):
        sample = next(r for r in validations if r['source_id'].endswith(f'-{index:04d}')
                      and r['metadata']['output_mode']=='patch')
        source = copy.deepcopy(sources[sample['source_id']])
        old_values = [v for values in source['table']['values'] for v in values]
        used = set(old_values + [int(r['value']) for r in sample['metadata']['draft']])
        # Preserve the chart maximum and therefore the old axis range.
        candidates = [v for v in range(11, min(180, max(old_values))) if v not in used]
        fresh = random.Random(SEED+3100003+index).choice(candidates)
        row, col = source['target_cells'][0]
        previous = source['table']['values'][row][col]
        if source['render_kind']!='table':
            assert previous != max(old_values), 'Selected probe must preserve original chart maximum'
        source['table']['values'][row][col] = fresh
        source['correct_records'][0]['value'] = str(fresh)
        image = ART/'counterfactual_images'/f'val{index:04d}.png'
        image.parent.mkdir(parents=True, exist_ok=True)
        render_source(source).save(image)
        # Verify all non-target cells and rendered metadata remain identical.
        parent = sources[sample['source_id']]
        changes = [(i,j) for i in range(4) for j in range(3)
                   if parent['table']['values'][i][j] != source['table']['values'][i][j]]
        assert changes == [(row,col)] and fresh not in used
        for adapter in ('ordinary_data', 'intervention_data'):
            old = original_synthetic[adapter, sample['id']]
            jobs.append(dict(id=f'cf{index:04d}:{adapter}', kind='counterfactual',
                source_id=sample['source_id'], variant='counterfactual_image', oracle=False, forced=False,
                request=dict(prompt=sample['prompt'], images=[dict(path=str(image),sha256=sha(image),physical_page=1)],
                    adapter=adapter, max_pixels=512**2,max_tokens=1024,prefix='',backend='fla',
                    draft=sample['metadata']['draft'],pages=[1]),
                evaluation_only=dict(expected_records=source['correct_records'],original_result=old,
                    original_response=responses[old['request_fingerprint']],
                    original_correct_records=sample['metadata']['correct_records'],
                    changed_cell=[row,col],old_source_value=previous,new_source_value=fresh)))
        cf_sources.append(dict(source_id=sample['source_id'],source=source,changed_cell=[row,col],
            old_value=previous,new_value=fresh,image_path=str(image),image_sha256=sha(image)))
    assert len(jobs)==65 and sum('reference' not in r for r in jobs)==60
    # Small same-checkpoint backend probes use original inputs and have no new task labels.
    real_anchor = next(r for r in jobs if r['id']=='mmlb-0120:full512:intervention_data')
    synthetic = next(r for r in validations if r['source_id'].endswith('-0006') and r['metadata']['output_mode']=='patch')
    anchors = [dict(id='kernel_real0120', request=real_anchor['request']),
        dict(id='kernel_synthetic0006', request=dict(prompt=synthetic['prompt'],
            images=[dict(path=synthetic['image_path'],sha256=sha(synthetic['image_path']),physical_page=1)],
            adapter='intervention_data',max_pixels=512**2,max_tokens=128,prefix='',backend='fla',
            draft=synthetic['metadata']['draft'],pages=[1]))]
    for anchor in anchors:
        for backend in ('fla','reference'):
            request = dict(anchor['request'],backend=backend,max_tokens=128)
            jobs.insert(0,dict(id=anchor['id']+':'+backend,kind='kernel',variant=backend,
                              request=request,oracle=False,forced=False))
    plan = dict(version='T031_v1',cases=CASES,errors=ERRORS,seed=SEED,
                new_generation_cap=64,prefix_forward_cap=74,jobs=jobs)
    save(OUT/'plan.json',plan)
    save(OUT/'counterfactual_sources.json',cf_sources)
    print(json.dumps({'jobs':len(jobs),'new_generations':sum('reference' not in r for r in jobs)}))


def verify():
    frozen = json.loads((OUT/'freeze.json').read_text())
    for name, expected in frozen['files'].items():
        if sha(ROOT/name) != expected:
            raise ValueError('Frozen diagnostic input changed: '+name)
    return frozen


@contextmanager
def reference_backend(enabled):
    if not enabled:
        yield; return
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qmod
    names = ('torch_chunk_gated_delta_rule','torch_recurrent_gated_delta_rule')
    previous = {name:getattr(qmod,name) for name in names}
    try:
        for name,fn in previous.items():
            setattr(qmod,name,inspect.unwrap(fn))
        yield
    finally:
        for name,fn in previous.items():
            setattr(qmod,name,fn)


class Engine:
    def __init__(self):
        import torch
        from peft import PeftModel
        from src.t030.train import load_model
        self.torch=torch;torch.set_num_threads(8)
        self.model,self.processor=load_model(str(MODEL),device='cuda:0')
        self.model=PeftModel.from_pretrained(self.model,OLD_ART/'adapters/ordinary_data',
            adapter_name='ordinary_data',is_trainable=False)
        self.model.load_adapter(OLD_ART/'adapters/intervention_data',adapter_name='intervention_data',is_trainable=False)
        self.model.eval()
        self.prefix_cache={r['key']:r['result'] for r in rows(OUT/'prefix_responses.jsonl')}
        self.forward_count=len(rows(OUT/'prefix_invocations.jsonl'))
        self.gen_count=len(rows(OUT/'generation_invocations.jsonl'))
        vocab_size=self.model.config.text_config.vocab_size
        decoded=self.processor.tokenizer.batch_decode([[i] for i in range(vocab_size)],skip_special_tokens=False)
        self.classes={c:[i for i,s in enumerate(decoded) if s.lstrip().startswith(c)] for c in (']','{')}
        save(OUT/'action_token_classes.json',dict(prefix=ACTION_PREFIX,
            classes={k:dict(ids=v,decoded=[decoded[i] for i in v]) for k,v in self.classes.items()}))

    @contextmanager
    def active(self,adapter,backend):
        if adapter!='base':self.model.set_adapter(adapter)
        with reference_backend(backend=='reference'):
            if adapter=='base':
                with self.model.disable_adapter():yield
            else:yield

    def inputs(self,request):
        from PIL import Image
        content=[]
        for item in request['images']:
            assert sha(item['path'])==item['sha256']
            with Image.open(item['path']) as im:content.append(dict(type='image',image=im.convert('RGB').copy()))
        content.append(dict(type='text',text=request['prompt']))
        self.processor.image_processor.size={'shortest_edge':256**2,'longest_edge':request['max_pixels']}
        value=self.processor.apply_chat_template([dict(role='user',content=content)],tokenize=True,
            add_generation_prompt=True,return_dict=True,return_tensors='pt',enable_thinking=False)
        assert value['input_ids'].shape[1]<=24576
        return value.to('cuda:0')

    def extended(self,inputs,prefix):
        if not prefix:return inputs
        extra=self.torch.tensor([self.processor.tokenizer.encode(prefix,add_special_tokens=False)],
            device=inputs['input_ids'].device,dtype=inputs['input_ids'].dtype)
        result=dict(inputs);result['input_ids']=self.torch.cat((inputs['input_ids'],extra),dim=1)
        result['attention_mask']=self.torch.cat((inputs['attention_mask'],self.torch.ones_like(extra)),dim=1)
        for name in ('mm_token_type_ids','token_type_ids'):
            if name in inputs:result[name]=self.torch.cat((inputs[name],self.torch.zeros_like(extra)),dim=1)
        return result

    def prefix(self,request,inputs,save_logits=False):
        key=digest({k:v for k,v in request.items() if k not in ('max_tokens','prefix')})
        if key in self.prefix_cache:return self.prefix_cache[key]
        self.forward_count+=1
        if self.forward_count>74:raise RuntimeError('Prefix forward cap exceeded')
        append(OUT/'prefix_invocations.jsonl',dict(key=key,unix=time.time(),number=self.forward_count))
        forced=self.extended(inputs,ACTION_PREFIX)
        with self.active(request['adapter'],request['backend']),self.torch.inference_mode():
            output=self.model(**forced,logits_to_keep=1,use_cache=False)
        logits=output.logits[0,-1].float().cpu();probs=logits.softmax(-1)
        values={c:float(probs[ids].sum()) for c,ids in self.classes.items()}
        top=logits.topk(8)
        result=dict(empty_event_mass=values[']'],edit_event_mass=values['{'],
            other_mass=1-values[']']-values['{'],
            conditional_edit_mass=values['{']/(values[']']+values['{']) if values[']']+values['{'] else None,
            top=[dict(token_id=int(i),text=self.processor.tokenizer.decode([int(i)]),logit=float(v))
                 for i,v in zip(top.indices,top.values)],format_prefix=ACTION_PREFIX)
        if save_logits:
            path=ART/'kernel_logits'/f'{key}.pt';path.parent.mkdir(parents=True,exist_ok=True)
            self.torch.save(logits,path);result['logits_path']=str(path);result['logits_sha256']=sha(path)
        self.prefix_cache[key]=result
        append(OUT/'prefix_responses.jsonl',dict(key=key,result=result))
        del output,forced,logits,probs
        return result

    def run(self,job):
        request=job['request'];started=time.monotonic()
        inputs=self.inputs(request);self.torch.cuda.reset_peak_memory_stats()
        p=self.prefix(request,inputs,job['kind']=='kernel')
        if 'reference' in job:
            response=job['reference']['response']
            text=response['text'];completion=response['completion_tokens'];reason=response['finish_reason']
            new=False
        else:
            self.gen_count+=1
            if self.gen_count>64:raise RuntimeError('New generation cap exceeded')
            append(OUT/'generation_invocations.jsonl',dict(id=job['id'],number=self.gen_count,unix=time.time()))
            value=self.extended(inputs,request['prefix'])
            self.torch.manual_seed(SEED)
            with self.active(request['adapter'],request['backend']),self.torch.inference_mode():
                output=self.model.generate(**value,max_new_tokens=request['max_tokens'],do_sample=False,use_cache=True)
            generated=output[0,value['input_ids'].shape[1]:]
            text=request['prefix']+self.processor.tokenizer.decode(generated,skip_special_tokens=True)
            completion=len(generated);reason='length' if completion==request['max_tokens'] else 'stop';new=True
            del value,output,generated
        parsed=None;after=None;error=None
        try:
            if reason=='length':raise ValueError('Truncated generation')
            parsed=parse_json(text)
            after=apply_output(request['draft'],parsed,'patch',request['pages'])
        except (ValueError,KeyError,TypeError,AttributeError) as exc:error=str(exc)
        result=dict(id=job['id'],kind=job['kind'],variant=job['variant'],adapter=request['adapter'],
            new_generation=new,text=text,completion_tokens=completion,finish_reason=reason,
            prompt_tokens=inputs['input_ids'].shape[1],image_grid_thw=inputs['image_grid_thw'].cpu().tolist(),
            raw_empty_edits=isinstance(parsed,dict) and parsed.get('edits')==[],
            parse_error=error,records_after=after,
            semantic_changed=semantic_records(after)!=semantic_records(request['draft']) if after is not None else None,
            action_probabilities=p,seconds=time.monotonic()-started,
            peak_memory_bytes=self.torch.cuda.max_memory_allocated())
        if job['kind']=='counterfactual':
            expected=canonical(job['evaluation_only']['expected_records'])
            project=lambda rs:[{k:v for k,v in r.items() if k!='evidence'} for r in canonical(rs)]
            result['exact_counterfactual_ledger_recovered']=after is not None and project(after)==project(expected)
        del inputs;self.torch.cuda.empty_cache()
        return result


def monitor(stop):
    while not stop.wait(2):
        try:
            raw=subprocess.check_output(['nvidia-smi','--id=0','--query-gpu=memory.free,memory.used',
                '--format=csv,noheader,nounits'],text=True)
            free,used=[int(x.strip()) for x in raw.split(',')]
            append(OUT/'gpu_monitor.jsonl',dict(unix=time.time(),free_mib=free,used_mib=used,pid=os.getpid()))
            if free<6144:os.kill(os.getpid(),signal.SIGTERM);return
        except Exception:
            os.kill(os.getpid(),signal.SIGTERM);return


def run():
    frozen=verify();plan=json.loads((OUT/'plan.json').read_text())
    for name,expected in frozen['artifacts'].items():
        if sha(name)!=expected:raise ValueError('Diagnostic artifact changed: '+name)
    journal=rows(OUT/'requests.jsonl');ended={r['id'] for r in journal if r['event']=='end'}
    if any(r['event']=='start' and r['id'] not in ended for r in journal):
        raise RuntimeError('Unsettled diagnostic call; no automatic retry')
    if any(r['event']=='end' and not r['success'] for r in journal):
        raise RuntimeError('Failed diagnostic call requires explicit review; no automatic retry')
    done={r['id'] for r in rows(OUT/'responses.jsonl')}
    jobs=[r for r in plan['jobs'] if r['id'] not in done]
    if not jobs:return
    previous=rows(OUT/'responses.jsonl')
    signal.signal(signal.SIGTERM,lambda *_: (_ for _ in ()).throw(KeyboardInterrupt('GPU headroom or stop signal')))
    stop=threading.Event();thread=threading.Thread(target=monitor,args=(stop,),daemon=True);thread.start()
    try:
        engine=Engine()
        for job in jobs:
            verify();spec=dict(job['request'],freeze_sha256=sha(OUT/'freeze.json'))
            append(OUT/'requests.jsonl',dict(event='start',id=job['id'],spec=spec,
                fingerprint=digest(spec),unix=time.time(),reference=job.get('reference')))
            try:
                result=engine.run(job);result['request_fingerprint']=digest(spec)
                append(OUT/'responses.jsonl',result)
                append(OUT/'requests.jsonl',dict(event='end',id=job['id'],success=True,unix=time.time()))
            except BaseException as exc:
                append(OUT/'requests.jsonl',dict(event='end',id=job['id'],success=False,
                    error_type=type(exc).__name__,error=str(exc)[:1000],unix=time.time()))
                raise
            print(json.dumps(dict(id=job['id'],empty=result['raw_empty_edits'],error=result['parse_error'],
                seconds=round(result['seconds'],2),edit_mass=result['action_probabilities']['conditional_edit_mass'])),flush=True)
        save(OUT/'completion.json',dict(status='complete',jobs=len(done)+len(jobs),
            new_generations=engine.gen_count,prefix_forwards_this_process=engine.forward_count,
            response_sha256=sha(OUT/'responses.jsonl'),freeze_sha256=sha(OUT/'freeze.json')))
        for name,expected in frozen['artifacts'].items():
            if sha(name)!=expected:raise ValueError('Diagnostic artifact changed during run: '+name)
    finally:stop.set();thread.join(timeout=5)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=('build','run'))
    args=p.parse_args();os.environ.setdefault('CUDA_VISIBLE_DEVICES','0')
    if os.environ['CUDA_VISIBLE_DEVICES']!='0':raise ValueError('GPU0 only')
    {'build':build,'run':run}[args.action]()


if __name__=='__main__':main()
