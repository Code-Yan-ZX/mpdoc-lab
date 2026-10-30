"""CPU-only complete-denominator, raw receipt and causal gate tests."""
from copy import deepcopy
import base64
import hashlib
from pathlib import Path
import tempfile
import unittest
from src.t051 import analysis as a
from src.t051 import grade as g
from src.t051.common import wire
from src.t051.test_grade import fixture
from src.t021_revision.response import extract_final


def cost(calls,token=10):
    return dict(calls=calls,prompt_tokens=token*calls,completion_tokens=2*calls,unknown_usage_calls=0,
                image_exposures=2*calls,image_blocks_sent=2*calls,requested_candidates=calls,
                generated_candidates=calls,length_choices=0,model_http_seconds=float(calls),request_ids=[f'old-{i}' for i in range(calls)])


def dataset(n=8):
    public=[];truth=[];refs=[];results=[];labels=[];ph=g.digest('plan')
    for i in range(n):
        case,true,ref,pair=fixture(i);public.append(case);truth.append(true);refs.append(ref)
        case['reference_cost']=cost(3);case['reference_public_sha256']={arm:g.digest(a.reference_projection(ref['references'][arm]['generation'])) for arm in g.REFERENCE_ARMS}
        cache=g.reference_entries(true,ref)
        for result in pair:
            new=cost(1);new['request_ids']=[result['arm']+str(i)];inherited=deepcopy(case['reference_cost']);total={k:new[k]+inherited[k] for k in a.COST_NUMBERS}
            result.update(total,new_cost=new,reference_cost=inherited,new_http_calls=1,reused_http_calls=3,
                          new_request_ids=[result['arm']+str(i)],reference_request_ids=inherited['request_ids'])
            label=g.grade_result(result,true,cache,ph,None,lambda:None);results.append(result);labels.append(label);cache.append(g.cached_batch_entry(true,result,label))
    return dict(plan=dict(arms=list(g.ARMS),model='Qwen3.5-9B'),public_cases=public,truth_cases=truth,references=refs,generations=results,judgments=labels,plan_sha256=ph,splits=('formal',),expected_counts=dict(formal=n),bootstrap_replicates=400)


def score_fixture(data,sid,arm,score):
    """Synthetic labels with no network identity used only for pure stats tests."""
    result=next(r for r in data['generations'] if r['sample_id']==sid and r['arm']==arm)
    label=next(r for r in data['judgments'] if r['sample_id']==sid and r['arm']==arm)
    # Give each arm a novel output so this synthetic raw standing label has no cache.
    answer=f'synthetic-{arm}-{sid}-{score}'
    result.update(predicted_answer=answer,final_extraction=dict(status='success',answer=answer))
    true=next(t for t in data['truth_cases'] if t['sample_id']==sid)
    raw=dict(doc_id=true['input']['doc_id'],question=true['input']['question'],ground_truth=true['input']['answer'],predicted_answer=answer,score=score,explanation='{"binary_correctness":'+str(score)+'}')
    label.clear();label.update(g.base_record(result,true,data['plan_sha256']),score=score,unresolved_judge=False,raw_judgment=raw,judgment_source='standing_evaluator',judge_request_ids=[1000+len(answer)],new_judge_physical_requests=1)
    refresh_cache_labels(data,sid)


def refresh_cache_labels(data,sid):
    true=next(t for t in data['truth_cases'] if t['sample_id']==sid)
    ref=next(r for r in data['references'] if r['sample_id']==sid)
    cache=g.reference_entries(true,ref)
    for arm in g.ARMS:
        result=next(r for r in data['generations'] if r['sample_id']==sid and r['arm']==arm)
        i=next(i for i,r in enumerate(data['judgments']) if r['sample_id']==sid and r['arm']==arm)
        label=data['judgments'][i]
        if label['judgment_source'] in ('reference_judgment_reuse','same_batch_judgment_reuse'):
            label=g.grade_result(result,true,cache,data['plan_sha256'],None,lambda:None);data['judgments'][i]=label
        cache.append(g.cached_batch_entry(true,result,label))


class CompletenessTests(unittest.TestCase):
    def test_complete_denominator_and_five_prespecified_contrasts(self):
        data=dataset();summary=a.analyze_data(**data)
        self.assertEqual(summary['status'],'complete');formal=summary['effects']['formal'];self.assertEqual(formal['n'],8)
        self.assertEqual(len(formal['paired']),5);self.assertEqual(formal['paired'][0]['arm_a'],g.ARMS[0]);self.assertEqual(formal['paired'][0]['arm_b'],g.ARMS[1])
        self.assertEqual(formal['cost'][g.ARMS[0]]['new_physical_generation']['calls'],8)
        self.assertEqual(formal['cost'][g.ARMS[0]]['inherited_generation_attributed']['calls'],24)
        self.assertEqual(formal['cost'][g.ARMS[0]]['complete_pipeline_attributed']['calls'],32)
        self.assertFalse(summary['decision']['innovation_claim']);self.assertFalse(summary['decision']['external_sota_claim'])
    def test_missing_or_unresolved_withholds_all_effects(self):
        for field in ('generations','judgments'):
            data=dataset();data[field].pop()
            if field=='generations':data['judgments'].pop()
            summary=a.analyze_data(**data);self.assertEqual(summary['status'],'progress_only');self.assertNotIn('effects',summary)
        data=dataset();data['judgments'][0]['unresolved_judge']=True;data['judgments'][0]['score']=None
        summary=a.analyze_data(**data);self.assertEqual(summary['status'],'progress_only');self.assertNotIn('effects',summary)
    def test_interface_completion_produces_no_accuracy_or_effect(self):
        data=dataset(6)
        for key in ('public_cases','truth_cases','references','generations','judgments'):
            for record in data[key]:record['split']='interface'
        # Regenerate references and labels with the interface identities.
        public=[];truth=[];refs=[];results=[];labels=[]
        for i in range(6):
            case,true,ref,pair=fixture(i,split='interface');case['reference_cost']=cost(3);case['reference_public_sha256']={arm:g.digest(a.reference_projection(ref['references'][arm]['generation'])) for arm in g.REFERENCE_ARMS}
            cache=g.reference_entries(true,ref)
            for result in pair:
                new=cost(1);new['request_ids']=[result['arm']+str(i)];inherited=deepcopy(case['reference_cost']);result.update({k:new[k]+inherited[k] for k in a.COST_NUMBERS},new_cost=new,reference_cost=inherited,new_http_calls=1,reused_http_calls=3,new_request_ids=new['request_ids'],reference_request_ids=inherited['request_ids'])
                label=g.grade_result(result,true,cache,data['plan_sha256'],None,lambda:None);results.append(result);labels.append(label);cache.append(g.cached_batch_entry(true,result,label))
            public.append(case);truth.append(true);refs.append(ref)
        data.update(public_cases=public,truth_cases=truth,references=refs,generations=results,judgments=labels,splits=('interface',),expected_counts=dict(interface=6))
        summary=a.analyze_data(**data);self.assertEqual(summary['status'],'interface_complete_no_effects');self.assertNotIn('effects',summary)
    def test_duplicate_bool_or_mutated_full_result_is_invalid(self):
        for kind in ('duplicate','bool','extra_result_field','private_hash'):
            data=dataset()
            if kind=='duplicate':data['generations'].append(deepcopy(data['generations'][0]))
            elif kind=='bool':data['judgments'][0]['score']=True
            elif kind=='extra_result_field':data['generations'][0]['extra']=1
            else:data['generations'][0]['input_sha256']=g.digest(data['truth_cases'][0]['input'])
            summary=a.analyze_data(**data);self.assertEqual(summary['status'],'invalid_progress_only');self.assertNotIn('effects',summary)
    def test_known_execution_failure_stays_in_denominator(self):
        data=dataset();result=data['generations'][0];result.update(predicted_answer='',execution_status='failed',known_execution_failure=True,final_extraction=dict(status='missing_terminal',answer=''))
        true=data['truth_cases'][0];cache=g.reference_entries(true,data['references'][0]);data['judgments'][0]=g.grade_result(result,true,cache,data['plan_sha256'],None,lambda:None)
        refresh_cache_labels(data,true['sample_id'])
        summary=a.analyze_data(**data);self.assertEqual(summary['status'],'complete');self.assertEqual(summary['effects']['formal']['arms'][g.ARMS[0]]['correct'],7);self.assertEqual(summary['effects']['formal']['n'],8)
        self.assertEqual(summary['effects']['formal']['arms'][g.ARMS[0]]['execution_failures'],1)
    def test_inherited_cost_cannot_be_zero_or_same_as_new(self):
        for change in ('zero','call','tokens','ids'):
            data=dataset();result=data['generations'][0]
            if change=='zero':result['reference_cost']=cost(0)
            elif change=='call':result['calls']=1
            elif change=='tokens':result['prompt_tokens']=result['new_cost']['prompt_tokens']
            else:result['new_request_ids']=result['reference_request_ids'][:1]
            summary=a.analyze_data(**data);self.assertEqual(summary['status'],'invalid_progress_only')
    def test_complete_strata_reconstruct_primary(self):
        data=dataset();score_fixture(data,'synthetic-0',g.ARMS[0],0);score_fixture(data,'synthetic-1',g.ARMS[1],0)
        summary=a.analyze_data(**data);self.assertEqual(summary['status'],'complete');formal=summary['effects']['formal']
        pair=formal['paired'][0];self.assertEqual((pair['b_wins'],pair['b_losses'],pair['net_correct']),(1,1,0))
        for kind in ('by_group','by_candidate_source','by_pipeline_execution'):
            for field in ('n','b_wins','b_losses','net_correct'):self.assertEqual(sum(s['paired'][0][field] for s in formal[kind].values()),pair[field])
    def test_gate_requires_eight_net_ci_and_all_reference_accuracy(self):
        data=dataset(12)
        for case in data['public_cases'][:8]:score_fixture(data,case['sample_id'],g.ARMS[0],0)
        summary=a.analyze_data(**data);self.assertEqual(summary['status'],'complete');decision=summary['decision'];self.assertTrue(decision['statistical_gate_passed']);self.assertEqual(decision['status'],'source_review_required');self.assertFalse(decision['source_review_completed']);self.assertEqual(decision['automatic_actions'],[])
        data=dataset(12)
        for case in data['public_cases'][:7]:score_fixture(data,case['sample_id'],g.ARMS[0],0)
        summary=a.analyze_data(**data);self.assertFalse(summary['decision']['statistical_gate_passed']);self.assertEqual(summary['decision']['status'],'do_not_train_this_recipe')
    def test_bootstrap_clusters_are_physical_pdf_not_filename(self):
        data=dataset();summary=a.analyze_data(**data);pair=summary['effects']['formal']['paired'][0]
        self.assertEqual(pair['pdf_clusters'],4);self.assertEqual(pair['bootstrap_seed'],20261028047)
    def test_unknown_usage_aggregates_subtotal_but_not_false_total(self):
        values=[cost(1),dict(cost(1),unknown_usage_calls=1,prompt_tokens=0,completion_tokens=0)]
        aggregate=a.aggregate_cost(values);self.assertIsNone(aggregate['prompt_tokens']);self.assertEqual(aggregate['prompt_tokens_recorded_subtotal'],10)
    def test_report_overwrites_stale_effect_csv_on_incomplete(self):
        data=dataset();complete=a.analyze_data(**data);data['judgments'].pop();incomplete=a.analyze_data(**data)
        with tempfile.TemporaryDirectory() as directory:
            a.write_report(directory,complete);self.assertGreater(len(Path(directory,'paired.csv').read_text().splitlines()),1)
            a.write_report(directory,incomplete);self.assertEqual(len(Path(directory,'paired.csv').read_text().splitlines()),1)


class ReceiptTests(unittest.TestCase):
    def receipt(self,path):
        case,true,ref,pair=fixture();result=pair[0];arm=result['arm'];images={1:b'synthetic-png-1',4:b'synthetic-png-4'}
        content=[dict(type='text',text='Synthetic ordinary checking prompt')]
        for page,image in images.items():
            content.extend([dict(type='text',text=f'Physical PDF page {page}'),dict(type='image_url',image_url=dict(detail='high',url='data:image/png;base64,'+base64.b64encode(image).decode()))])
        payload=dict(seed=case['seed'],n=1,messages=[dict(role='user',content=content)],model='docmemo-model',max_tokens=16384,stream=False,temperature=.1,top_p=.001,repetition_penalty=1.05,chat_template_kwargs=dict(enable_thinking=False))
        case['page_image_sha256']={str(p):hashlib.sha256(v).hexdigest() for p,v in images.items()}
        case['target_payloads'][arm]['sha256']=g.digest(payload)
        text='<final_answer>5</final_answer>'
        # Use the actual frozen final parser syntax.
        text='{"response_type":"answer","answer":"5"}'
        final=extract_final(text,finish_reason='stop')
        if final['status']!='success':
            text='{"type":"answer","answer":"5"}';final=extract_final(text,finish_reason='stop')
        body=dict(choices=[dict(finish_reason='stop',message=dict(content=text))],usage=dict(prompt_tokens=10,completion_tokens=2))
        request=wire(path/'request.json.gz',payload);response=wire(path/'response.json.gz',body)
        start=dict(event='start',request_id='new-1',sample_id=case['sample_id'],arm=arm,split='formal',plan_sha256=result['plan_sha256'],payload_sha256=g.digest(payload),n=1,seed=case['seed'],request=request)
        end=dict(start,event='end',outcome='received',status_code=200,response=response,usage=body['usage'],choices_count=1,finish_reasons=['stop'],seconds=1.0)
        new=cost(1);new.update(request_ids=['new-1'])
        result.update(new_request_ids=['new-1'],new_cost=new,predicted_answer=final['answer'],final_extraction=final,execution_status='success' if final['status']=='success' else 'failed',final_finish_reason='stop',known_execution_failure=final['status']!='success')
        return [start,end],result,case
    def test_raw_model_answer_and_usage_are_reconstructed(self):
        with tempfile.TemporaryDirectory() as directory:
            events,result,case=self.receipt(Path(directory));report=a.audit_new_requests(events,[result],[case],result['plan_sha256']);self.assertTrue(report['complete'],report)
            result['predicted_answer']='tampered';report=a.audit_new_requests(events,[result],[case],result['plan_sha256']);self.assertFalse(report['complete']);self.assertTrue(any('extraction differs' in e for e in report['validation_errors']))
    def test_missing_or_malformed_usage_keeps_unknown_subtotal(self):
        from src.t051.common import read_wire,usage_cost
        for usage in ({},None,dict(prompt_tokens=True,completion_tokens=2),dict(prompt_tokens=-1,completion_tokens=2)):
            with self.subTest(usage=usage),tempfile.TemporaryDirectory() as directory:
                path=Path(directory);events,result,case=self.receipt(path)
                body=read_wire(events[1]['response']);body['usage']=usage
                events[1].update(response=wire(path/'unknown-usage.json.gz',body),usage=usage)
                result['new_cost'].update(usage_cost(usage))
                report=a.audit_new_requests(events,[result],[case],result['plan_sha256'])
                self.assertTrue(report['complete'],report)
                aggregate=a.aggregate_cost([result['new_cost']]);self.assertIsNone(aggregate['prompt_tokens']);self.assertEqual(aggregate['unknown_usage_calls'],1)
                judge=a.aggregate_judge_usage([dict(usage=usage)]);self.assertIsNone(judge['prompt_tokens']);self.assertEqual(judge['unknown_usage_calls'],1)
    def test_runner_materialization_matches_grader_and_cost_contract(self):
        from src.t051.runner import materialized_result
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);events,result,case=self.receipt(path)
            _,true,ref,_=fixture();case['reference_cost']=cost(3)
            case['reference_public_sha256']={arm:g.digest(a.reference_projection(ref['references'][arm]['generation'])) for arm in g.REFERENCE_ARMS}
            events[1]['image_count']=2
            actual=materialized_result(case,result['arm'],result['plan_sha256'],events[1])
            g.validate_result(actual,case,true,result['plan_sha256']);self.assertEqual(a.cost_errors(actual,case),[])
            self.assertEqual(actual['calls'],4);self.assertEqual(actual['new_http_calls'],1);self.assertEqual(actual['reused_http_calls'],3)
    def test_duplicate_or_end_without_start_never_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            events,result,case=self.receipt(Path(directory))
            for malformed in (events+[deepcopy(events[0])],[events[1]],events+[dict(events[1],request_id='foreign-end')]):
                report=a.audit_new_requests(malformed,[result],[case],result['plan_sha256']);self.assertFalse(report['complete']);self.assertTrue(report['validation_errors'])


if __name__=='__main__':unittest.main()
