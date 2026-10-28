"""CPU-only recovery identity, own-method cache and standing judge tests."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch
from src.t048 import grade as g
from src.t048.common import REFERENCE_ARMS,COST_FIELDS

def response_bytes(score=1, *, finish='stop'):
    return json.dumps(dict(model=g.MODEL, choices=[dict(finish_reason=finish,message=dict(content=json.dumps({'binary_correctness':score})))],usage=dict(prompt_tokens=40,completion_tokens=5,total_tokens=45))).encode()


class FakeClient:
    def __init__(self,outcomes=None):
        self.outcomes=list(outcomes or [response_bytes()]);self.calls=[];self.options=[]
        self.chat=SimpleNamespace(completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=self.create)))
    def with_options(self,**options):self.options.append(options);return self
    def create(self,**kwargs):
        self.calls.append(kwargs);outcome=self.outcomes.pop(0) if len(self.outcomes)>1 else self.outcomes[0]
        if isinstance(outcome,Exception):raise outcome
        status,outcome=outcome if isinstance(outcome,tuple) else (200,outcome)
        return SimpleNamespace(status_code=status,http_response=SimpleNamespace(content=outcome))
    def close(self):pass


def cost(calls,*,unknown=0,prefix='old'):
    return dict(calls=calls,prompt_tokens=10*(calls-unknown),completion_tokens=2*(calls-unknown),
        unknown_usage_calls=unknown,image_exposures=2*calls,image_blocks_sent=2*calls,
        requested_candidates=calls,generated_candidates=calls-unknown,length_choices=0,
        model_http_seconds=float(calls),request_ids=[prefix+str(i) for i in range(calls)])


def fixture(index=0,*,split='formal',missing_label=False):
    inp=dict(doc_id='synthetic.pdf',question=f'Fictional value {index}?',answer='5',evidence_pages=[1],evidence_sources=['table'])
    truth=dict(sample_id=f'case-{index}',split=split,pdf_sha256=g.digest('pdf'+str(index//2)),group='single',input=inp)
    public={k:truth[k] for k in ('sample_id','split','pdf_sha256')};public.update(doc_id=inp['doc_id'],question=inp['question'],input_sha256=g.digest({k:inp[k] for k in ('doc_id','question')}),source_status={arm:'reference_reuse' for arm in g.ARMS})
    references=dict(truth,references={})
    for arm in (*REFERENCE_ARMS,*g.ARMS):
        generation=dict(sample_id=truth['sample_id'],arm=arm,split=split,pdf_sha256=truth['pdf_sha256'],input_sha256=g.digest(inp),plan_sha256=g.digest('old'+arm),predicted_answer='5',execution_status='success',pages_for_qa=[1],final_extraction=dict(status='success',answer='5'),**cost(3,prefix=arm+'-'+str(index)+'-'))
        raw=dict(doc_id=inp['doc_id'],question=inp['question'],ground_truth='5',predicted_answer='5',score=1,explanation='{"binary_correctness":1}',error=None)
        judgment=dict(sample_id=truth['sample_id'],arm=arm,split=split,pdf_sha256=truth['pdf_sha256'],plan_sha256=generation['plan_sha256'],generation_fingerprint=g.fingerprint(generation,truth),predicted_answer='5',score=1,unresolved_judge=False,execution_failure=False,evaluator_sha256=g.EVALUATOR_SHA,judge_model=g.MODEL,judge_max_tokens=512,judge_temperature=0,add_notanswerable=True,judgment_source='standing_evaluator')
        references['references'][arm]=dict(generation=generation,judgment=None if missing_label and arm in g.ARMS else judgment,raw_judgment=raw,reference_provenance=dict(original_generation_sha256=g.digest(generation)))
    results=[]
    for arm in g.ARMS:
        original=references['references'][arm]['generation'];old_cost={key:deepcopy(original[key]) for key in COST_FIELDS}
        result=dict(sample_id=truth['sample_id'],split=split,pdf_sha256=truth['pdf_sha256'],arm=arm,input_sha256=public['input_sha256'],plan_sha256=g.digest('newplan'),predicted_answer='5',execution_status='success',pages_for_qa=[1],final_extraction=dict(status='success',answer='5'),generation_source='reference_reuse',outcome_known=True,known_execution_failure=False,**old_cost)
        result.update(reference_cost=old_cost,new_cost=cost(0),new_http_calls=0,reused_http_calls=3,replayed_http_calls=0,prior_unknown_http_calls=0,new_request_ids=[],reference_request_ids=old_cost['request_ids'])
        results.append(result)
    return public,truth,references,results


def payload():return dict(model=g.MODEL,max_tokens=512,temperature=0,messages=[dict(role='user',content='synthetic')])


class RecoveryIdentityTests(unittest.TestCase):
    def test_exact_old_same_method_label_reused_without_client(self):
        public,truth,container,pair=fixture()
        for result in pair:
            g.validate_result(result,public,truth,result['plan_sha256']);ref=g.reference_entry(truth,container,result['arm']);factory=Mock(side_effect=AssertionError('No API'))
            record=g.grade_result(result,truth,ref,result['plan_sha256'],None,factory);self.assertEqual(record['judgment_source'],'reference_judgment_reuse');self.assertEqual(record['reference_generation_sha256'],g.digest(ref['generation']));g.validate_prior(record,result,truth,result['plan_sha256'],reference=ref);factory.assert_not_called()
    def test_completed_prediction_change_or_fullgt_change_is_rejected(self):
        _,truth,container,pair=fixture();ref=g.reference_entry(truth,container,pair[0]['arm'])
        with self.assertRaises(ValueError):g.reusable_reference(dict(pair[0],predicted_answer='6'),truth,ref)
        changed=deepcopy(truth);changed['input']['answer']='6'
        with self.assertRaises(ValueError):g.reference_entry(changed,container,pair[0]['arm'])
        changed=deepcopy(truth);changed['input']['evidence_pages']=[2]
        with self.assertRaises(ValueError):g.reference_entry(changed,container,pair[0]['arm'])
    def test_completed_pages_final_metadata_or_cost_cannot_change(self):
        _,truth,container,pair=fixture();ref=g.reference_entry(truth,container,pair[0]['arm'])
        for change in (dict(pages_for_qa=[2]),dict(calls=4),dict(prompt_tokens=99),dict(request_ids=['changed']),dict(final_extraction=dict(status='success',answer='5',reason='changed'))):
            with self.subTest(change=change),self.assertRaises(ValueError):g.reusable_reference(dict(pair[0],**change),truth,ref)
    def test_no_cross_method_cache_even_when_prediction_equal(self):
        _,truth,container,pair=fixture();wrong=g.reference_entry(truth,container,'A_sd')
        with self.assertRaises(ValueError):g.reusable_reference(pair[0],truth,wrong)
    def test_missing_old_label_invokes_standing_evaluator_without_new_generation(self):
        _,truth,container,pair=fixture(missing_label=True);result=pair[0];ref=g.reference_entry(truth,container,result['arm'])
        self.assertIsNone(g.reusable_reference(result,truth,ref))
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);plan=dict(original_judge_physical_calls=30,deadline_unix=time.time()+300,limits=dict(judge_http=400));journal=g.Journal(plan,result['plan_sha256'],art=p/'art',out=p/'out');client=FakeClient()
            record=g.grade_result(result,truth,ref,result['plan_sha256'],journal,lambda:client);self.assertEqual(record['judgment_source'],'standing_evaluator');self.assertEqual(len(client.calls),1);g.validate_prior(record,result,truth,result['plan_sha256'],reference=ref,journal=journal)
    def test_old_bool_or_invalid_raw_label_stops_without_retry(self):
        _,truth,container,pair=fixture();bad=deepcopy(container);bad['references'][pair[0]['arm']]['judgment']['score']=True
        with self.assertRaises(ValueError):g.reference_entry(truth,bad,pair[0]['arm'])
        bad=deepcopy(container);bad['references'][pair[0]['arm']]['raw_judgment']['ground_truth']='other'
        with self.assertRaises(ValueError):g.reference_entry(truth,bad,pair[0]['arm'])
    def test_unknown_result_cannot_be_zero(self):
        public,truth,container,pair=fixture()
        for changed in (dict(pair[0],outcome_known=False),dict(pair[0],execution_status='unknown')):
            with self.assertRaises(ValueError):g.validate_result(changed,public,truth,pair[0]['plan_sha256'])
            with self.assertRaises(ValueError):g.grade_result(changed,truth,None,pair[0]['plan_sha256'],None,Mock(side_effect=AssertionError('No judge for unknown')))
    def test_new_terminal_failure_zero_is_not_transport_failure(self):
        public,truth,container,pair=fixture();result=pair[0];public['source_status'][result['arm']]='new_generation';container['references'].pop(result['arm']);result.update(generation_source='new_http',execution_status='failed',predicted_answer='',final_extraction=dict(status='missing_terminal',answer=''))
        g.validate_result(result,public,truth,result['plan_sha256']);record=g.grade_result(result,truth,None,result['plan_sha256'],None,Mock());self.assertEqual(record['score'],0);self.assertEqual(record['judgment_source'],'execution_failure_zero')
    def test_old_settled_failure_zero_is_reused_unchanged(self):
        public,truth,container,pair=fixture();result=pair[0];entry=container['references'][result['arm']]
        entry['generation'].update(execution_status='failed',predicted_answer='',final_extraction=dict(status='missing_terminal',answer=''))
        entry['judgment'].update(predicted_answer='',execution_failure=True,score=0,judgment_source='execution_failure_zero',generation_fingerprint=g.fingerprint(entry['generation'],truth))
        entry['raw_judgment']=None
        result.update(execution_status='failed',predicted_answer='',final_extraction=dict(status='missing_terminal',answer=''))
        ref=g.reference_entry(truth,container,result['arm']);factory=Mock(side_effect=AssertionError('No API'));record=g.grade_result(result,truth,ref,result['plan_sha256'],None,factory)
        self.assertEqual(record['score'],0);self.assertEqual(record['judgment_source'],'reference_judgment_reuse');factory.assert_not_called()
    def test_interface_gate_is_public_and_all_twelve_are_required(self):
        public=[];truth={};refs={};results=[];labels=[]
        for i in range(6):
            case,t,ref,pair=fixture(i,split='interface');public.append(case);truth[t['sample_id']]=t;refs[t['sample_id']]=ref
            for result in pair:results.append(result);labels.append(g.grade_result(result,t,g.reference_entry(t,ref,result['arm']),result['plan_sha256'],None,Mock()))
        with tempfile.TemporaryDirectory() as directory:
            receipt=g.write_interface_gate(public,results,labels,truth,refs,results[0]['plan_sha256'],out=directory);self.assertEqual(receipt['count'],12);self.assertEqual(set(receipt['entries'][0]),{'sample_id','arm','result_sha256','settled'})
            self.assertIsNone(g.write_interface_gate(public,results[:-1],labels,truth,refs,results[0]['plan_sha256'],out=directory))


class JournalTests(unittest.TestCase):
    def test_strict_numeric_binary_and_normal_completion(self):
        for value in (0,1,0.0,1.0):self.assertTrue(g.inspect_response(response_bytes(value),200)['valid'])
        for value in (True,False,'1',None,2):self.assertFalse(g.inspect_response(response_bytes(value),200)['valid'])
        for status,finish in [(500,'stop'),(200,'length'),(400,'stop')]:self.assertFalse(g.inspect_response(response_bytes(finish=finish),status)['valid'])
        self.assertRaises(ValueError,g.strict_json,'{"x":1,"x":2}')
    def test_valid_wire_replay_without_second_request(self):
        with tempfile.TemporaryDirectory() as directory:
            plan=dict(original_judge_physical_calls=30,limits=dict(judge_http=400),deadline_unix=time.time()+300);path=Path(directory);client=FakeClient()
            journal=g.Journal(plan,'hash',art=path/'art',out=path/'out');journal.request(client,'one',payload());self.assertEqual(len(client.calls),1)
            journal=g.Journal(plan,'hash',art=path/'art',out=path/'out');journal.request(client,'one',payload());self.assertEqual(len(client.calls),1)
            self.assertEqual(client.options[0]['max_retries'],0)
    def test_only_connection_or_timeout_gets_one_explicit_retry(self):
        APIConnectionError=type('APIConnectionError',(Exception,),{})
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);plan=dict(original_judge_physical_calls=30,limits=dict(judge_http=400),deadline_unix=time.time()+300);client=FakeClient([APIConnectionError(),response_bytes()])
            journal=g.Journal(plan,'hash',art=path/'art',out=path/'out');journal.request(client,'one',payload());self.assertEqual(len(client.calls),2)
            g.Journal(plan,'hash',art=path/'art',out=path/'out')
    def test_invalid_response_halts_and_restart_never_retries(self):
        for reply in [response_bytes(True),response_bytes(finish='length'),(500,response_bytes())]:
            with self.subTest(reply=reply),tempfile.TemporaryDirectory() as directory:
                path=Path(directory);plan=dict(original_judge_physical_calls=30,limits=dict(judge_http=400),deadline_unix=time.time()+300);client=FakeClient([reply]);journal=g.Journal(plan,'hash',art=path/'art',out=path/'out')
                with self.assertRaises(RuntimeError):journal.request(client,'one',payload())
                with self.assertRaises(RuntimeError):g.Journal(plan,'hash',art=path/'art',out=path/'out')
                self.assertEqual(len(client.calls),1)
    def test_budget_and_deadline_stop_before_http(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);plan=dict(original_judge_physical_calls=30,limits=dict(judge_http=1),deadline_unix=time.time()+300);client=FakeClient();journal=g.Journal(plan,'hash',art=path/'art',out=path/'out');journal.request(client,'one',payload())
            with self.assertRaises(RuntimeError):journal.request(client,'two',payload())
            plan['deadline_unix']=time.time()-1
            with self.assertRaises(RuntimeError):g.Journal(plan,'hash',art=path/'art',out=path/'out').request(client,'three',payload())
            self.assertEqual(len(client.calls),1)
    def test_combined_original_judge_budget_cannot_exceed_2200(self):
        with tempfile.TemporaryDirectory() as directory:
            p=Path(directory);plan=dict(original_judge_physical_calls=2199,deadline_unix=time.time()+300,limits=dict(judge_http=400));journal=g.Journal(plan,'hash',art=p/'art',out=p/'out');client=FakeClient();journal.request(client,'one',payload())
            with self.assertRaises(RuntimeError):journal.request(client,'two',payload())
            self.assertEqual(len(client.calls),1)
    def test_evaluator_swallowed_invalid_wire_stays_unresolved_never_zero(self):
        _,truth,container,pair=fixture();result=pair[0];ref=g.reference_entry(truth,container,result['arm'])
        result.update(predicted_answer='17',generation_source='new_http',final_extraction=dict(status='success',answer='17'))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);plan=dict(original_judge_physical_calls=30,limits=dict(judge_http=400),deadline_unix=time.time()+300)
            journal=g.Journal(plan,result['plan_sha256'],art=path/'art',out=path/'out');client=FakeClient([response_bytes(True)])
            record=g.grade_result(result,truth,ref,result['plan_sha256'],journal,lambda:client)
            self.assertTrue(record['unresolved_judge']);self.assertIsNone(record['score']);self.assertEqual(len(client.calls),1)
            with self.assertRaises(RuntimeError):g.validate_prior(record,result,truth,result['plan_sha256'],reference=ref,journal=journal)
    def test_unchanged_evaluator_payload_is_replayed_from_bytes(self):
        _,truth,_,_=fixture();reply=g.objectify(json.loads(response_bytes()))
        class Replay:
            calls=[]
            def create(self,**kwargs):self.calls.append(kwargs);return reply
        wrapper=Replay();raw=g.evaluate(truth,'5',wrapper)
        self.assertEqual(len(wrapper.calls),1);self.assertTrue(g.valid_raw_judgment(raw,truth,'5'));self.assertEqual(wrapper.calls[0]['model'],'gpt-6-luna');self.assertEqual(wrapper.calls[0]['max_tokens'],512);self.assertEqual(wrapper.calls[0]['temperature'],0)


if __name__=='__main__':unittest.main()
