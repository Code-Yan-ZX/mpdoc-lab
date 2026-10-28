"""CPU-only adversarial judge, cache identity, replay and isolation tests."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from src.t047 import grade as g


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


def fixture(index=0, *, split='formal'):
    inp=dict(doc_id='synthetic.pdf',question=f'What is fictional value {index}?',answer='5',evidence_pages=[1],evidence_sources=['table'],answer_format='number')
    truth=dict(sample_id=f'synthetic-{index}',split=split,input=inp,group='single',pdf_sha256=g.digest(f'pdf-{index//2}'))
    public=dict(sample_id=truth['sample_id'],split=split,doc_id=inp['doc_id'],question=inp['question'],pdf_sha256=truth['pdf_sha256'],input_sha256=g.digest({k:inp[k] for k in ('doc_id','question')}),seed=20261028047+index,selected_reader_pages=[1,4],target_payloads={arm:dict(sha256=g.digest(arm+str(index))) for arm in g.ARMS})
    reference=dict(truth,references={})
    for arm in g.REFERENCE_ARMS:
        old=dict(sample_id=truth['sample_id'],arm=arm,split=split,pdf_sha256=truth['pdf_sha256'],input_sha256=g.digest(inp),plan_sha256=g.digest(arm+'plan'),predicted_answer='5',execution_status='success',final_extraction=dict(status='success',answer='5'))
        raw=dict(doc_id=inp['doc_id'],question=inp['question'],ground_truth='5',predicted_answer='5',score=1,explanation='{"binary_correctness":1}',error=None)
        label=dict(sample_id=truth['sample_id'],arm=arm,split=split,pdf_sha256=truth['pdf_sha256'],plan_sha256=old['plan_sha256'],generation_fingerprint=g.fingerprint(old,truth),predicted_answer='5',score=1,unresolved_judge=False,execution_failure=False,evaluator_sha256=g.EVALUATOR_SHA,judge_model=g.MODEL,judge_max_tokens=512,judge_temperature=0,add_notanswerable=True,judgment_source='standing_evaluator')
        reference['references'][arm]=dict(generation=old,judgment=label,raw_judgment=raw,reference_provenance=dict(raw_identity=g.digest(arm)))
    results=[]
    for arm in g.ARMS:
        results.append(dict(sample_id=truth['sample_id'],arm=arm,split=split,pdf_sha256=truth['pdf_sha256'],input_sha256=public['input_sha256'],plan_sha256=g.digest('plan'),target_payload_sha256=public['target_payloads'][arm]['sha256'],pages_for_qa=[1,4],predicted_answer='5',execution_status='success',final_extraction=dict(status='success',answer='5'),generation_source='new_http',outcome_known=True,known_execution_failure=False))
    return public,truth,reference,results


def payload():return dict(model=g.MODEL,max_tokens=512,temperature=0,messages=[dict(role='user',content='synthetic')])


class IdentityTests(unittest.TestCase):
    def test_full_gt_change_rejected_despite_same_question_and_prediction(self):
        _,truth,ref,results=fixture();changed=deepcopy(truth);changed['input']['answer']='6'
        with self.assertRaisesRegex(ValueError,'full input'):g.reference_entries(changed,ref)
        changed=deepcopy(truth);changed['input']['evidence_pages']=[2]
        with self.assertRaises(ValueError):g.reference_entries(changed,ref)
    def test_same_answer_conflicting_labels_use_declared_first_never_higher_score(self):
        _,truth,ref,results=fixture();first=ref['references'][g.REFERENCE_ARMS[0]]
        first['judgment']['score']=0;first['raw_judgment'].update(score=0,explanation='{"binary_correctness":0}')
        cache=g.reference_entries(truth,ref);out=g.grade_result(results[0],truth,cache,results[0]['plan_sha256'],None,Mock(side_effect=AssertionError('No API')))
        self.assertEqual(out['score'],0);self.assertEqual(out['reference_arm'],g.REFERENCE_ARMS[0])
        self.assertEqual(out['matching_reference_count'],2);self.assertTrue(out['matching_reference_score_conflict'])
        self.assertEqual([r['score'] for r in out['matching_references']],[0,1])
        self.assertEqual(out['reference_generation_sha256'],g.digest(first['generation']))
        self.assertEqual(out['reference_raw_judgment_sha256'],g.digest(first['raw_judgment']))
    def test_invalid_second_reference_not_skipped_when_first_matches(self):
        _,truth,ref,results=fixture();ref['references'][g.REFERENCE_ARMS[1]]['judgment']['score']=True
        with self.assertRaises(ValueError):g.reference_entries(truth,ref)
    def test_generation_public_hash_excludes_full_gt(self):
        public,truth,ref,results=fixture();g.validate_result(results[0],public,truth,results[0]['plan_sha256'])
        self.assertNotEqual(public['input_sha256'],g.digest(truth['input']))
        for change in [dict(input_sha256=g.digest(truth['input'])),dict(outcome_known=False),dict(generation_source='reference_reuse'),dict(pages_for_qa=[1]),dict(predicted_answer='6')]:
            with self.subTest(change=change),self.assertRaises(ValueError):g.validate_result(dict(results[0],**change),public,truth,results[0]['plan_sha256'])
    def test_known_failure_zero_but_unknown_rejected(self):
        public,truth,ref,results=fixture();result=dict(results[0],predicted_answer='',execution_status='failed',known_execution_failure=True,final_extraction=dict(status='missing_terminal',answer=''))
        g.validate_result(result,public,truth,result['plan_sha256'])
        make=Mock(side_effect=AssertionError('No API'));out=g.grade_result(result,truth,g.reference_entries(truth,ref),result['plan_sha256'],None,make)
        self.assertEqual(out['score'],0);self.assertEqual(out['judgment_source'],'execution_failure_zero');make.assert_not_called()
        with self.assertRaises(ValueError):g.validate_result(dict(result,execution_status='unknown'),public,truth,result['plan_sha256'])
    def test_exact_batch_reuse_preserves_complete_original_identity(self):
        _,truth,ref,results=fixture();cache=g.reference_entries(truth,ref)
        # Both original reference answers differ; the B label is the only matching cache.
        for entry in cache:
            entry['generation']['predicted_answer']='other';entry['generation']['final_extraction']['answer']='other'
            entry['raw_judgment']['predicted_answer']='other';entry['judgment'].update(predicted_answer='other',generation_fingerprint=g.fingerprint(entry['generation'],truth))
        b=g.base_record(results[0],truth,results[0]['plan_sha256'])
        raw=dict(doc_id=truth['input']['doc_id'],question=truth['input']['question'],ground_truth='5',predicted_answer='5',score=1,explanation='{"binary_correctness":1}')
        b.update(score=1,unresolved_judge=False,raw_judgment=raw,judgment_source='standing_evaluator',new_judge_physical_requests=1,judge_request_ids=[1])
        cache.append(g.cached_batch_entry(truth,results[0],b));out=g.grade_result(results[1],truth,cache,results[1]['plan_sha256'],None,Mock())
        self.assertEqual(out['judgment_source'],'same_batch_judgment_reuse');self.assertEqual(out['reference_generation_sha256'],g.digest(results[0]));g.validate_prior(out,results[1],truth,results[1]['plan_sha256'],references=cache)
        with self.assertRaises(ValueError):g.validate_prior(dict(out,reference_generation_sha256=g.digest('projection')),results[1],truth,results[1]['plan_sha256'],references=cache)
    def test_prior_unresolved_cannot_be_reissued(self):
        _,truth,ref,results=fixture();cache=g.reference_entries(truth,ref);out=g.grade_result(results[0],truth,cache,results[0]['plan_sha256'],None,Mock());out['unresolved_judge']=True
        with self.assertRaisesRegex(RuntimeError,'unresolved'):g.validate_prior(out,results[0],truth,results[0]['plan_sha256'],references=cache)
    def test_interface_gate_contains_no_private_label_fields(self):
        public=[];truths={};refs={};results=[];labels=[]
        for i in range(6):
            case,true,ref,pair=fixture(i,split='interface');public.append(case);truths[true['sample_id']]=true;refs[true['sample_id']]=ref;cache=g.reference_entries(true,ref)
            for result in pair:
                label=g.grade_result(result,true,cache,result['plan_sha256'],None,Mock());results.append(result);labels.append(label);cache.append(g.cached_batch_entry(true,result,label))
        with tempfile.TemporaryDirectory() as directory:
            receipt=g.write_interface_gate(public,results,labels,truths,refs,results[0]['plan_sha256'],out=directory)
            self.assertEqual(receipt['count'],12)
            from src.t047.runner import interface_gate
            interface_gate(results,receipt,public,results[0]['plan_sha256'])
            self.assertEqual(set(receipt['entries'][0]),{'sample_id','arm','result_sha256','settled'})
            self.assertIsNone(g.write_interface_gate(public,results[:-1],labels,truths,refs,results[0]['plan_sha256'],out=directory))
            self.assertFalse(Path(directory,'interface_gate.json').exists())

    def test_c_first_generation_waits_for_declared_b_cache(self):
        public,truth,ref,pair=fixture()
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);out=path/'out';art=path/'art';out.mkdir();art.mkdir()
            truth_path=art/'truth.jsonl';ref_path=art/'refs.jsonl'
            g.append(truth_path,truth);g.append(ref_path,ref)
            plan=dict(limits=dict(judge_http=400),deadline_unix=time.time()+300,
                      artifacts=dict(truth_cases=dict(path=str(truth_path)),reference_cases=dict(path=str(ref_path))))
            g.append(out/'arms'/g.ARMS[1]/'results.jsonl',pair[1])
            make=Mock(side_effect=AssertionError('No HTTP'))
            with patch.object(g,'OUT',out),patch.object(g,'ART',art),patch('src.t047.common.load_frozen',return_value=(plan,pair[0]['plan_sha256'],[public])):
                g.grade_available('formal',client_factory=make)
                self.assertFalse((out/'judgments.jsonl').exists())
                g.append(out/'arms'/g.ARMS[0]/'results.jsonl',pair[0]);g.grade_available('formal',client_factory=make)
                self.assertEqual([r['arm'] for r in g.rows(out/'judgments.jsonl')],list(g.ARMS))
            make.assert_not_called()


class JournalTests(unittest.TestCase):
    def test_strict_numeric_binary_and_normal_completion(self):
        for value in (0,1,0.0,1.0):self.assertTrue(g.inspect_response(response_bytes(value),200)['valid'])
        for value in (True,False,'1',None,2):self.assertFalse(g.inspect_response(response_bytes(value),200)['valid'])
        for status,finish in [(500,'stop'),(200,'length'),(400,'stop')]:self.assertFalse(g.inspect_response(response_bytes(finish=finish),status)['valid'])
        self.assertRaises(ValueError,g.strict_json,'{"x":1,"x":2}')
    def test_valid_wire_replay_without_second_request(self):
        with tempfile.TemporaryDirectory() as directory:
            plan=dict(limits=dict(judge_http=400),deadline_unix=time.time()+300);path=Path(directory);client=FakeClient()
            journal=g.Journal(plan,'hash',art=path/'art',out=path/'out');journal.request(client,'one',payload());self.assertEqual(len(client.calls),1)
            journal=g.Journal(plan,'hash',art=path/'art',out=path/'out');journal.request(client,'one',payload());self.assertEqual(len(client.calls),1)
            self.assertEqual(client.options[0]['max_retries'],0)
    def test_only_connection_or_timeout_gets_one_explicit_retry(self):
        APIConnectionError=type('APIConnectionError',(Exception,),{})
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);plan=dict(limits=dict(judge_http=400),deadline_unix=time.time()+300);client=FakeClient([APIConnectionError(),response_bytes()])
            journal=g.Journal(plan,'hash',art=path/'art',out=path/'out');journal.request(client,'one',payload());self.assertEqual(len(client.calls),2)
            g.Journal(plan,'hash',art=path/'art',out=path/'out')
    def test_invalid_response_halts_and_restart_never_retries(self):
        for reply in [response_bytes(True),response_bytes(finish='length'),(500,response_bytes())]:
            with self.subTest(reply=reply),tempfile.TemporaryDirectory() as directory:
                path=Path(directory);plan=dict(limits=dict(judge_http=400),deadline_unix=time.time()+300);client=FakeClient([reply]);journal=g.Journal(plan,'hash',art=path/'art',out=path/'out')
                with self.assertRaises(RuntimeError):journal.request(client,'one',payload())
                with self.assertRaises(RuntimeError):g.Journal(plan,'hash',art=path/'art',out=path/'out')
                self.assertEqual(len(client.calls),1)
    def test_budget_and_deadline_stop_before_http(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);plan=dict(limits=dict(judge_http=1),deadline_unix=time.time()+300);client=FakeClient();journal=g.Journal(plan,'hash',art=path/'art',out=path/'out');journal.request(client,'one',payload())
            with self.assertRaises(RuntimeError):journal.request(client,'two',payload())
            plan['deadline_unix']=time.time()-1
            with self.assertRaises(RuntimeError):g.Journal(plan,'hash',art=path/'art',out=path/'out').request(client,'three',payload())
            self.assertEqual(len(client.calls),1)
    def test_evaluator_swallowed_invalid_wire_stays_unresolved_never_zero(self):
        _,truth,ref,pair=fixture();result=pair[0]
        result.update(predicted_answer='17',final_extraction=dict(status='success',answer='17'))
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory);plan=dict(limits=dict(judge_http=400),deadline_unix=time.time()+300)
            journal=g.Journal(plan,result['plan_sha256'],art=path/'art',out=path/'out');client=FakeClient([response_bytes(True)])
            record=g.grade_result(result,truth,g.reference_entries(truth,ref),result['plan_sha256'],journal,lambda:client)
            self.assertTrue(record['unresolved_judge']);self.assertIsNone(record['score']);self.assertEqual(len(client.calls),1)
            with self.assertRaises(RuntimeError):g.validate_prior(record,result,truth,result['plan_sha256'],references=g.reference_entries(truth,ref),journal=journal)
    def test_unchanged_evaluator_payload_is_replayed_from_bytes(self):
        _,truth,_,_=fixture();reply=g.objectify(json.loads(response_bytes()))
        class Replay:
            calls=[]
            def create(self,**kwargs):self.calls.append(kwargs);return reply
        wrapper=Replay();raw=g.evaluate(truth,'5',wrapper)
        self.assertEqual(len(wrapper.calls),1);self.assertTrue(g.valid_raw_judgment(raw,truth,'5'));self.assertEqual(wrapper.calls[0]['model'],'gpt-6-luna');self.assertEqual(wrapper.calls[0]['max_tokens'],512);self.assertEqual(wrapper.calls[0]['temperature'],0)


if __name__=='__main__':unittest.main()
