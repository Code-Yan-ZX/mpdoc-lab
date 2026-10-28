"""CPU-only fixed-denominator, technical-expense and ranking tests."""
from copy import deepcopy
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from src.t048 import grade as g
from src.t048 import analysis as a
from src.t048.test_grade import fixture,cost


def dataset(n=8):
    public=[];truth=[];refs=[];results=[];labels=[]
    for i in range(n):
        case,true,ref,pair=fixture(i);public.append(case);truth.append(true);refs.append(ref)
        for result in pair:
            label=g.grade_result(result,true,g.reference_entry(true,ref,result['arm']),result['plan_sha256'],None,lambda:None)
            results.append(result);labels.append(label)
    return dict(plan=dict(arms=list(g.ARMS),model='Qwen3.5-9B'),public_cases=public,truth_cases=truth,references=refs,generations=results,judgments=labels,plan_sha256=g.digest('newplan'),splits=('formal',),expected_counts=dict(formal=n),bootstrap_replicates=400)


def set_score(data,sid,arm,score):
    true=next(c for c in data['truth_cases'] if c['sample_id']==sid)
    container=next(c for c in data['references'] if c['sample_id']==sid)
    entry=container['references'][arm];entry['judgment']['score']=score
    entry['raw_judgment'].update(score=score,explanation='{"binary_correctness":'+str(score)+'}')
    if arm in g.ARMS:
        i=next(i for i,r in enumerate(data['generations']) if r['sample_id']==sid and r['arm']==arm)
        result=data['generations'][i];data['judgments'][i]=g.grade_result(result,true,g.reference_entry(true,container,arm),data['plan_sha256'],None,lambda:None)


def continuation(data,sid,arm):
    case=next(c for c in data['public_cases'] if c['sample_id']==sid)
    true=next(c for c in data['truth_cases'] if c['sample_id']==sid)
    container=next(c for c in data['references'] if c['sample_id']==sid);container['references'].pop(arm)
    case['source_status'][arm]='replay_unknown'
    i=next(i for i,r in enumerate(data['generations']) if r['sample_id']==sid and r['arm']==arm)
    result=data['generations'][i];old=cost(3,unknown=1,prefix='prior-');new=cost(2,prefix='new-')
    result.update({k:old[k]+new[k] for k in a.COST_FIELDS},request_ids=old['request_ids']+new['request_ids'],reference_cost=old,new_cost=new,
                  generation_source='technical_continuation',reused_http_calls=3,prior_unknown_http_calls=1,new_http_calls=2,replayed_http_calls=2,
                  reference_request_ids=old['request_ids'],new_request_ids=new['request_ids'])
    raw=dict(doc_id=true['input']['doc_id'],question=true['input']['question'],ground_truth='5',predicted_answer='5',score=1,explanation='{"binary_correctness":1}')
    label=g.base_record(result,true,data['plan_sha256']);label.update(score=1,unresolved_judge=False,raw_judgment=raw,judgment_source='standing_evaluator',new_judge_physical_requests=1,judge_request_ids=[999])
    data['judgments'][i]=label


class CompleteCohortTests(unittest.TestCase):
    def test_all_seven_rank_only_after_all_160_logic_fixture_complete(self):
        data=dataset();summary=a.analyze_data(**data);self.assertEqual(summary['status'],'complete')
        effect=summary['effects']['formal'];self.assertEqual(len(effect['ranking']),7);self.assertEqual(len(effect['paired']),21)
        self.assertEqual([p['direction'] for p in effect['primary']],['B_doclens - A_sd','D_docpilot - A_sd'])
        self.assertTrue(all(row['rank']==1 for row in effect['ranking']))
        self.assertFalse(summary['original_continuous_T045']);self.assertFalse(summary['decision']['sota_claim']);self.assertFalse(summary['decision']['innovation_claim'])
    def test_one_missing_or_unresolved_recovery_withholds_all_ranking(self):
        for kind in ('generation','label','unresolved'):
            data=dataset()
            if kind=='generation':data['generations'].pop();data['judgments'].pop()
            elif kind=='label':data['judgments'].pop()
            else:data['judgments'][0].update(unresolved_judge=True,score=None)
            summary=a.analyze_data(**data);self.assertEqual(summary['status'],'progress_only');self.assertNotIn('effects',summary)
    def test_missing_baseline_or_mutated_reference_never_ranks(self):
        for kind in ('label','gt','prediction'):
            data=dataset()
            if kind=='label':data['references'][0]['references']['A_sd']['judgment']=None
            elif kind=='gt':data['references'][0]['input']['answer']='other'
            else:data['generations'][0]['predicted_answer']='changed'
            summary=a.analyze_data(**data);self.assertEqual(summary['status'],'invalid_progress_only');self.assertNotIn('effects',summary)
    def test_known_failure_keeps_denominator_and_zero(self):
        data=dataset();case=data['public_cases'][0];true=data['truth_cases'][0];container=data['references'][0];result=data['generations'][0];arm=result['arm']
        container['references'][arm]['generation'].update(execution_status='failed',predicted_answer='',final_extraction=dict(status='missing_terminal',answer=''))
        old=container['references'][arm];old['judgment'].update(predicted_answer='',execution_failure=True,score=0,judgment_source='execution_failure_zero',generation_fingerprint=g.fingerprint(old['generation'],true));old['raw_judgment']=None
        result.update(execution_status='failed',predicted_answer='',final_extraction=dict(status='missing_terminal',answer=''))
        data['judgments'][0]=g.grade_result(result,true,g.reference_entry(true,container,arm),data['plan_sha256'],None,lambda:None)
        summary=a.analyze_data(**data);effect=summary['effects']['formal'];self.assertEqual(effect['n'],8);self.assertEqual(effect['arms'][arm]['correct'],7);self.assertEqual(effect['arms'][arm]['execution_failures'],1)
    def test_technical_unknown_cost_and_replacement_are_not_backfilled(self):
        data=dataset();continuation(data,'case-0',g.ARMS[0]);summary=a.analyze_data(**data);self.assertEqual(summary['status'],'complete')
        costview=summary['effects']['formal']['cost'][g.ARMS[0]]
        self.assertEqual(costview['cpu_replay_calls'],2)
        total=costview['complete_method_and_technical_attempts'];self.assertEqual(total['calls'],26)
        self.assertIsNone(total['prompt_tokens']);self.assertEqual(total['prompt_tokens_recorded_subtotal'],250)
        self.assertIsNone(total['generated_candidates']);self.assertEqual(total['generated_candidates_recorded_subtotal'],25)
        self.assertEqual(costview['new_recovery_physical_generation']['calls'],2);self.assertEqual(costview['prior_generation_attributed']['calls'],24)
    def test_unknown_generation_is_not_a_method_zero(self):
        data=dataset();data['generations'][0].update(outcome_known=False,execution_status='unknown')
        summary=a.analyze_data(**data);self.assertEqual(summary['status'],'invalid_progress_only');self.assertNotIn('effects',summary)
    def test_replay_and_old_unknown_cannot_disappear_from_attribution(self):
        for kind in ('replay_double_charge','unknown_known','missing_unknown_call','over64'):
            data=dataset();continuation(data,'case-0',g.ARMS[0]);result=data['generations'][0]
            if kind=='replay_double_charge':result['calls']+=result['replayed_http_calls']
            elif kind=='unknown_known':result['reference_cost']['unknown_usage_calls']=0
            elif kind=='missing_unknown_call':result['reused_http_calls']-=1
            else:result['calls']=65
            summary=a.analyze_data(**data);self.assertEqual(summary['status'],'invalid_progress_only')
    def test_rank_and_primary_directions_keep_original_label_values(self):
        data=dataset();set_score(data,'case-0',g.ARMS[0],0);set_score(data,'case-1',g.ARMS[0],0);set_score(data,'case-0',g.ARMS[1],0)
        effect=a.analyze_data(**data)['effects']['formal'];b,d=effect['primary']
        self.assertEqual((b['net_correct'],d['net_correct']),(-2,-1));self.assertEqual(effect['ranking'][-1]['method'],'B_doclens')
        self.assertTrue(all(row['accuracy_percent'] in (75,87.5,100) for row in effect['ranking']))
    def test_physical_pdf_cluster_and_strata_reconstruct(self):
        data=dataset();set_score(data,'case-0',g.ARMS[0],0);continuation(data,'case-1',g.ARMS[1]);effect=a.analyze_data(**data)['effects']['formal']
        self.assertEqual(effect['physical_pdf_clusters'],4);self.assertEqual(effect['primary'][0]['bootstrap_seed'],20261028048)
        for key in ('by_group','by_generation_source','by_pipeline_execution'):
            for index,pair in enumerate(effect['paired']):
                for field in ('n','b_wins','b_losses','net_correct'):self.assertEqual(sum(v['paired'][index][field] for v in effect[key].values()),pair[field])
    def test_mutated_full_result_bool_score_duplicate_are_invalid(self):
        for kind in ('fullresult','bool','duplicate'):
            data=dataset()
            if kind=='fullresult':data['generations'][0]['extra_runtime_field']=1
            elif kind=='bool':data['judgments'][0]['score']=True
            else:data['generations'].append(deepcopy(data['generations'][0]))
            summary=a.analyze_data(**data);self.assertEqual(summary['status'],'invalid_progress_only');self.assertNotIn('effects',summary)
    def test_stale_effect_csv_is_cleared_when_records_missing(self):
        data=dataset();complete=a.analyze_data(**data);data['judgments'].pop();partial=a.analyze_data(**data)
        with tempfile.TemporaryDirectory() as directory:
            a.write_report(directory,complete);self.assertEqual(len(Path(directory,'paired.csv').read_text().splitlines()),22)
            a.write_report(directory,partial);self.assertEqual(len(Path(directory,'paired.csv').read_text().splitlines()),1)
    def test_docpilot_provenance_gap_and_native_fallback_not_hidden(self):
        summary=a.analyze_data(**dataset());limits=' '.join(summary['decision']['limitations'])
        self.assertIn('provenance gap remains',limits);self.assertIn('verified native terminal',limits)

class RunnerGradeContractTests(unittest.TestCase):
    def test_real_reused_result_passes_private_cache_and_cost_checks(self):
        from src.t048.runner import reused_result
        from src.t048.prepare import public_projection
        from src.t048.common import COST_FIELDS
        public,truth,container,pair=fixture()
        for arm in g.ARMS:
            original=container['references'][arm]['generation']
            # The native DocPilot result has extra generated state which is
            # intentionally absent from the public final-answer projection.
            if arm=='D_docpilot':
                original['final_extraction']['native_candidate']=dict(answer='5',rationale='synthetic native rationale')
                container['references'][arm]['judgment']['generation_fingerprint']=g.fingerprint(original,truth)
            projection=public_projection(original)
            reference=dict(sample_id=truth['sample_id'],arm=arm,generation=projection,projection_sha256=g.digest(projection),reference_cost={key:deepcopy(original[key]) for key in COST_FIELDS},logical_request_ids=original['request_ids'])
            actual=reused_result(public,arm,reference,g.digest('newplan'))
            g.validate_result(actual,public,truth,g.digest('newplan'));self.assertEqual(a.cost_errors(actual),[])
            private=g.reference_entry(truth,container,arm)
            record=g.grade_result(actual,truth,private,g.digest('newplan'),None,lambda: self.fail('A completed, graded result needs no client'))
            self.assertEqual(record['reference_generation_sha256'],g.digest(original))
            self.assertEqual(record['judgment_source'],'reference_judgment_reuse')

    def test_real_recorder_prefix_unknown_replacement_row_passes_grader_contract(self):
        import asyncio
        from src.t048.test_replay import fixture as wire_fixture,body
        from src.t048.test_runner import plan
        from src.t048.replay import project_case
        from src.t048.prepare import public_pair,cost_from_pairs
        from src.t048.runner import Recorder,Journal,sum_cost,identity
        from src.t021_revision.response import extract_final
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);case,pairs,payloads=wire_fixture(root)
            truth={key:case[key] for key in ('sample_id','split','pdf_sha256','input','group')}
            public=project_case(case);public.update(doc_id=public['input']['doc_id'],question=public['input']['question'],input_sha256=g.digest(public['input']),source_status={g.ARMS[0]:'replay_unknown'})
            replay=dict(pairs=[public_pair(*pair) for pair in pairs],reference_cost=cost_from_pairs(pairs),unknown_request_id='old3')
            sent=[]
            async def transport(payload):sent.append(payload);return 200,body('<answer>5</answer>')
            journal=Journal(plan(),'ph',art=root/'art',out=root/'out');recorder=Recorder(plan(),'ph',public,g.ARMS[0],journal,replay,transport)
            for step,payload in enumerate(payloads,1):response=asyncio.run(recorder.complete(payload,f'stage{step}'))
            final=extract_final(response['choices'][0]['message']['content'],finish_reason='stop')
            self.assertEqual(final['status'],'success')
            old,new=recorder.reference_cost,recorder.cost()
            actual=dict(**identity(public,g.ARMS[0],'ph'),**sum_cost([old,new]),reference_cost=old,new_cost=new,
                generation_source='technical_continuation',outcome_known=True,known_execution_failure=False,
                predicted_answer=final['answer'],execution_status='success',final_extraction=final,pages_for_qa=[],
                new_http_calls=new['calls'],reused_http_calls=old['calls'],prior_unknown_http_calls=1,
                replayed_http_calls=len(recorder.replayed),new_request_ids=new['request_ids'],reference_request_ids=old['request_ids'])
            g.validate_result(actual,public,truth,'ph');self.assertEqual(a.cost_errors(actual),[])
            self.assertEqual(len(sent),1);self.assertEqual(actual['calls'],4);self.assertEqual(actual['unknown_usage_calls'],1)
            costview=a.aggregate_cost([actual],prior_unknown=1);self.assertIsNone(costview['prompt_tokens']);self.assertEqual(costview['prompt_tokens_recorded_subtotal'],30);self.assertIsNone(costview['generated_candidates'])


class FinalAuditGateTests(unittest.TestCase):
    def directory(self,root):
        data=dataset();plan=deepcopy(data['plan']);plan.update(original_judge_physical_calls=0,deadline_unix=time.time()+300,limits=dict(judge_http=400))
        artifacts={}
        for name,key in (('truth_cases','truth_cases'),('reference_cases','references')):
            path=root/(name+'.jsonl')
            for row in data[key]:g.append(path,row)
            artifacts[name]=dict(path=str(path))
        old=root/'original_judge_requests.jsonl';old.write_text('');artifacts['original_judge_requests']=dict(path=str(old));plan['artifacts']=artifacts
        for row in data['generations']:g.append(root/'arms'/row['arm']/'results.jsonl',row)
        for row in data['judgments']:g.append(root/'judgments.jsonl',row)
        bound={str(root/'arms'/arm/'results.jsonl'):g.sha(root/'arms'/arm/'results.jsonl') for arm in g.ARMS}
        bound[str(root/'generation_requests.jsonl')]=None
        return data,plan,bound

    def test_full_scores_alone_do_not_bypass_required_raw_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);data,plan,bound=self.directory(root)
            with patch.object(a,'load_frozen',return_value=(plan,data['plan_sha256'],data['public_cases'])),patch.object(a,'EXPECTED_COUNTS',dict(formal=8,interface=6)):
                result=a.analyze_directory(root,split='formal')
            self.assertEqual(result['status'],'invalid_progress_only');self.assertNotIn('effects',result)
            self.assertIn('Complete effects require independent generation/replay audit',result['validation_errors'])

    def test_exact_audit_snapshot_required_and_contradictory_pass_rejected(self):
        for kind in ('valid','stale','errors'):
            with self.subTest(kind=kind),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);data,plan,bound=self.directory(root)
                audit=dict(plan_sha256=data['plan_sha256'],passed=True,bound_output_sha256=bound,errors=[])
                if kind=='stale':audit['bound_output_sha256'][str(root/'arms'/g.ARMS[0]/'results.jsonl')]='wrong'
                if kind=='errors':audit['errors']=['raw mismatch']
                g.save(root/'generation_audit.json',audit)
                with patch.object(a,'load_frozen',return_value=(plan,data['plan_sha256'],data['public_cases'])),patch.object(a,'EXPECTED_COUNTS',dict(formal=8,interface=6)):
                    result=a.analyze_directory(root,split='formal')
                self.assertEqual(result['status'],'complete' if kind=='valid' else 'invalid_progress_only')
                self.assertEqual('effects' in result,kind=='valid')


if __name__=='__main__':unittest.main()
