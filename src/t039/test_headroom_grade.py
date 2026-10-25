"""CPU/fake-transport tests; no real credentials, readers, judges or CUDA."""
from copy import deepcopy
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from src.t039 import headroom_grade as g
from src.t039.headroom_prepare import adapt_native_label


def wire(value=1, finish='stop'):
    return g.encoded(dict(id='synthetic-judge',model='gpt-6-luna',
        choices=[dict(finish_reason=finish,message=dict(content=json.dumps({'binary_correctness':value})))],
        usage=dict(prompt_tokens=12,completion_tokens=5,total_tokens=17)))


def fixture(split='formal', *, fail_all=False, alias_ro=True, answer=0):
    jobs,results,adapters=[],{},{}
    for i in range(2 if split=='interface' else 48):
        sid=f'synthetic-{split}-{i}';q=f'What is the fictional archive value for item{i}?'
        case=dict(sample_id=sid,doc_id=f'{sid}.pdf',question=q,question_sha256=g.digest(q),
            pdf_sha256=g.digest(['pdf',i,split]),total_pages=10,question_id=sid)
        label=dict(sample_id=sid,question_id=sid,pdf_sha256=case['pdf_sha256'],
            question_sha256=case['question_sha256'],answer=answer,answer_sha256=g.digest(answer),
            evidence_pages_1based=[2])
        adapters[sid]=dict(adapt_native_label(case,label),sample_id=sid,split=split)
        for arm in ('B','R')if split=='interface'else('B','R','O'):
            physical=f'{sid}:{"R"if alias_ro and arm=="O"else arm}'
            job=dict(job_id=f'{sid}:{arm}',sample_id=sid,split=split,arm=arm,
                pdf_sha256=case['pdf_sha256'],question_sha256=case['question_sha256'],
                input=dict(doc_id=case['doc_id'],question=q),physical_request_id=g.digest(['req',physical]),
                request_sha256=g.digest(['req',physical]))
            result=dict(job,execution_status='failed'if fail_all else'success',predicted_answer=''if fail_all else'0',
                answer_type=None if fail_all else'answer',final_finish_reason='length'if fail_all else'stop',
                response_sha256=g.digest(['raw-response',physical]),response_path='/synthetic/reader.bin')
            jobs.append(job);results[job['job_id']]=result
    logical,tasks=g.build_tasks(jobs,results,adapters,split)
    plan=dict(logical_items=logical,physical_judgments=tasks,deadline_unix=time.time()+10000,
        started_unix=time.time()-100,reader_plan_sha256=g.digest('reader'),
        prepared_manifest_sha256=g.digest('manifest'),reader_completion_sha256=g.digest('completion'),
        native_adapters_sha256=g.digest('all-native'),split=split)
    return jobs,results,adapters,plan


class FakeClient:
    def __init__(self, body=None, status=200, error=None):
        self.body=wire()if body is None else body;self.status=status;self.error=error
        self.calls=[];self.options=[];self.closed=False
        self.chat=Mock();self.chat.completions.with_raw_response.create=self.create
    def with_options(self,**kw):self.options.append(kw);return self
    def create(self,**payload):
        self.calls.append(payload)
        if self.error:raise self.error
        return Mock(status_code=self.status,http_response=Mock(content=self.body))
    def close(self):self.closed=True


class AdapterAndGroupingTests(unittest.TestCase):
    def test_native_zero_list_and_quoted_strings_preserved(self):
        for answer,text in [(0,'0'),(0.0,'0.0'),([0,2,2,'x'],'[0,2,2,"x"]'),('"A"','"A"')]:
            jobs,_,adapters,_=fixture('interface',answer=answer)
            target=g.validate_adapter(adapters[jobs[0]['sample_id']],jobs[0])
            self.assertEqual(target['answer'],text)
            self.assertEqual(g.digest(adapters[jobs[0]['sample_id']]['native_answer']),g.digest(answer))
    def test_changed_native_type_target_scope_and_question_rejected(self):
        jobs,_,adapters,_=fixture('interface');job=jobs[0];original=adapters[job['sample_id']]
        for key,value in [('native_answer',0.0),('native_answer_sha256',g.digest('0')),
                ('native_label_sha256',g.digest('different')),('judge_answer_text','[0]')]:
            with self.subTest(key=key),self.assertRaises(ValueError):g.validate_adapter(dict(original,**{key:value}),job)
        with self.assertRaises(ValueError):g.validate_adapter(original,dict(job,pdf_sha256=g.digest('other')))
    def test_exact_physical_RO_alias_shares_one_judgment_B_is_distinct(self):
        _,_,_,plan=fixture()
        self.assertEqual(len(plan['logical_items']),144);self.assertEqual(len(plan['physical_judgments']),96)
        first=plan['logical_items'][:3]
        self.assertEqual(first[1]['judge_key'],first[2]['judge_key'])
        self.assertNotEqual(first[0]['judge_key'],first[1]['judge_key'])
        _,_,_,unshared=fixture(alias_ro=False)
        self.assertEqual(len(unshared['physical_judgments']),144)
    def test_missing_case_or_arm_never_drops_the_fixed48_denominator(self):
        jobs,results,adapters,_=fixture()
        for subset in (jobs[:-1],jobs[3:]):
            with self.assertRaisesRegex(ValueError,'complete fixed'):g.build_tasks(subset,results,adapters,'formal')
        results.pop(jobs[0]['job_id'])
        with self.assertRaisesRegex(ValueError,'Missing/extra'):g.build_tasks(jobs,results,adapters,'formal')
    def test_non_normal_formal_still_has144_logical_rows_no_judge(self):
        _,_,_,plan=fixture(fail_all=True)
        self.assertEqual(len(plan['logical_items']),144);self.assertFalse(plan['physical_judgments'])
        self.assertEqual(sum(not x['normal_completion']for x in plan['logical_items']),144)
        with self.assertRaisesRegex(ValueError,'smoke'):fixture('interface',fail_all=True)
    def test_standing_prompt_is_unchanged_evaluator_with_explicit_settings(self):
        jobs,_,adapters,_=fixture('interface');sample=g.validate_adapter(adapters[jobs[0]['sample_id']],jobs[0])
        payload=g.standing_payload(sample,'0')
        self.assertEqual(payload['model'],'gpt-6-luna');self.assertEqual(payload['max_tokens'],512)
        self.assertEqual(payload['temperature'],0);self.assertEqual(len(payload['messages']),1)
        self.assertIn('Ground Truth Answer: 0',payload['messages'][0]['content'])
        self.assertIn('Binary correctness (0-1)',payload['messages'][0]['content'])
        for settings in [('other',True,512,0),('gpt-6-luna',False,512,0),
                         ('gpt-6-luna',True,513,0),('gpt-6-luna',True,512,.1)]:
            with self.assertRaises(ValueError):g.validate_settings(*settings)


class StrictWireTests(unittest.TestCase):
    def test_binary_zero_and_one_valid_but_boolean_and_malformed_values_not(self):
        for value in (0,1,0.,1.):self.assertTrue(g.inspect_wire(wire(value),200)['valid'])
        for value in (True,False,'1',None,2):self.assertFalse(g.inspect_wire(wire(value),200)['valid'])
        for body in (b'not json',g.encoded(dict(choices=[])),g.encoded(dict(choices=[dict(
                finish_reason='stop',message=dict(content='{}'))]))):
            self.assertFalse(g.inspect_wire(body,200)['valid'])
        self.assertFalse(g.inspect_wire(wire(),500)['valid'])
        self.assertFalse(g.inspect_wire(wire(finish='length'),200)['valid'])
    def test_duplicate_binary_JSON_field_is_not_a_valid_judgment(self):
        body=json.loads(wire());body['choices'][0]['message']['content']='{"binary_correctness":1,"binary_correctness":0}'
        self.assertFalse(g.inspect_wire(g.encoded(body),200)['valid'])
    def test_swallowed_evaluator_transport_error_zero_rejected(self):
        _,_,_,plan=fixture('interface');task=plan['physical_judgments'][0]
        class Broken:
            def create(self,**kw):raise RuntimeError('synthetic transport')
        raw=g.evaluate(task['sample'],task['prediction'],Broken())
        self.assertEqual(raw['score'],0)
        self.assertFalse(g.valid_evaluation(raw,task,g.inspect_wire(b'not-json',200)))
    def test_fabricated_score0_cannot_replace_missing_wire_or_target(self):
        _,_,_,plan=fixture('interface');task=plan['physical_judgments'][0]
        class Zero:
            def create(self,**kw):return g.objectify(json.loads(wire(0)))
        raw=g.evaluate(task['sample'],task['prediction'],Zero())
        self.assertTrue(g.valid_evaluation(raw,task,g.inspect_wire(wire(0),200)))
        self.assertFalse(g.valid_evaluation(dict(raw,ground_truth='different'),task,g.inspect_wire(wire(0),200)))
        self.assertFalse(g.valid_evaluation(raw,task,g.inspect_wire(wire(1),200)))


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.deadline=time.time()+1000
        self.journal=g.BudgetJournal(self.root,self.deadline)
        self.task=fixture('interface')[3]['physical_judgments'][0]
        self.ph=g.digest('phase')
    def test_response_bytes_durable_before_parse_and_zero_SDK_retries(self):
        client=FakeClient();original=g.inspect_wire
        def inspect(body,status):
            self.assertEqual((self.root/'raw/judge-0001.response.bin').read_bytes(),body)
            return original(body,status)
        with patch.object(g,'inspect_wire',side_effect=inspect):self.journal.request(client,self.task,'interface',self.ph)
        self.assertEqual(client.options[0]['max_retries'],0)
        self.assertGreater(client.options[0]['timeout'],0);self.assertLessEqual(client.options[0]['timeout'],600)
        starts,ends=g.journal_entries(self.journal.path)
        self.assertEqual(len(starts),1);self.assertEqual(ends[1]['usage']['total_tokens'],17)
    def test_durable_success_replay_does_not_reissue(self):
        client=FakeClient();self.journal.request(client,self.task,'interface',self.ph)
        replay=g.StandingWrapper(g.BudgetJournal(self.root,self.deadline),self.task,'interface',self.ph)
        raw=g.evaluate(self.task['sample'],self.task['prediction'],replay)
        self.assertEqual(raw['score'],1);self.assertEqual(len(client.calls),1)
    def test_unknown_start_blocks_any_resume(self):
        client=FakeClient();self.journal.request(client,self.task,'interface',self.ph)
        events=g.rows(self.journal.path);g.save_once(self.root/'original-events.json',events)
        # Remove anchor only in this synthetic crash fixture; unresolved start must still block.
        self.journal.anchor.unlink();self.journal.path.write_bytes(g.encoded(events[0])+b'\n')
        with self.assertRaisesRegex(RuntimeError,'Unknown physical'):g.BudgetJournal(self.root,self.deadline)
    def test_truncation_reset_and_raw_tamper_block(self):
        self.journal.request(FakeClient(),self.task,'interface',self.ph)
        original=self.journal.path.read_bytes();self.journal.path.write_bytes(b'')
        with self.assertRaisesRegex(ValueError,'truncated/reset'):g.BudgetJournal(self.root,self.deadline)
        self.journal.path.write_bytes(original);(self.root/'raw/judge-0001.response.bin').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'wire differs'):g.BudgetJournal(self.root,self.deadline)
    def test_transport_failure_never_becomes_retriable_or_accepted0(self):
        client=FakeClient(error=TimeoutError('synthetic'))
        wrapper=g.StandingWrapper(self.journal,self.task,'interface',self.ph,client)
        raw=g.evaluate(self.task['sample'],self.task['prediction'],wrapper)
        self.assertEqual(raw['score'],0);self.assertEqual(wrapper.request_id,1)
        self.assertEqual(len(client.calls),1)
        with self.assertRaisesRegex(RuntimeError,'failed/invalid'):g.BudgetJournal(self.root,self.deadline)
    def test_malformed_or_length_wire_preserved_but_blocks_future_requests(self):
        for name,body in [('json',b'invalid JSON'),('length',wire(finish='length'))]:
            root=self.root/name;j=g.BudgetJournal(root,self.deadline);client=FakeClient(body)
            try:j.request(client,self.task,'interface',self.ph)
            except RuntimeError:pass
            self.assertEqual((root/'raw/judge-0001.response.bin').read_bytes(),body)
            with self.assertRaisesRegex(RuntimeError,'failed/invalid'):g.BudgetJournal(root,self.deadline)
    def test_single_shared_hardcap148_and_interface4_formal144(self):
        client=FakeClient()
        for i in range(148):
            task=dict(self.task,judge_key=g.digest(['physical',i]))
            self.journal.request(client,task,'interface'if i<4 else'formal',self.ph)
        self.assertEqual(len(client.calls),148)
        for split in ('interface','formal'):
            with self.assertRaisesRegex(ValueError,'budget exhausted'):
                self.journal.request(client,dict(self.task,judge_key=g.digest(['extra',split])),split,self.ph)
        self.assertEqual(len(client.calls),148)
    def test_wrong_settings_and_deadline_reset_rejected_before_dispatch(self):
        client=FakeClient();bad=deepcopy(self.task);bad['payload']['max_tokens']=513
        bad['payload_sha256']=g.digest(bad['payload'])
        with self.assertRaisesRegex(ValueError,'Standing evaluator'):
            self.journal.request(client,bad,'interface',self.ph)
        self.assertFalse(client.calls);self.assertFalse(self.journal.path.exists())
        self.journal.request(client,self.task,'interface',self.ph)
        with self.assertRaisesRegex(ValueError,'deadline cannot move'):
            g.BudgetJournal(self.root,self.deadline+1)

    def test_total_wall_timeout_stops_slow_trickle_and_never_validates_late_result(self):
        class SlowFake(FakeClient):
            def create(self,**payload):
                self.calls.append(payload)
                time.sleep(.15)
                return Mock(status_code=200,http_response=Mock(content=wire()))
        client=SlowFake();self.journal.deadline=time.time()+.03
        with self.assertRaisesRegex(RuntimeError,'transport failed/unknown'):
            self.journal.request(client,self.task,'interface',self.ph)
        self.assertEqual(len(client.calls),1)
        self.assertFalse(self.journal.ends[1]['transport_completed'])
        with self.assertRaisesRegex(RuntimeError,'failed/invalid'):
            g.BudgetJournal(self.root,self.journal.deadline)

    def test_late_valid_wire_preserved_but_not_accepted_even_if_alarm_delivery_delayed(self):
        class LateFake(FakeClient):
            def create(self,**payload):
                self.calls.append(payload);time.sleep(.04)
                return Mock(status_code=200,http_response=Mock(content=wire(0)))
        self.journal.deadline=time.time()+.01
        with patch.object(g,'total_wall_timeout',return_value=nullcontext()):
            with self.assertRaisesRegex(RuntimeError,'after absolute deadline'):
                self.journal.request(LateFake(),self.task,'interface',self.ph)
        self.assertEqual((self.root/'raw/judge-0001.response.bin').read_bytes(),wire(0))
        with self.assertRaisesRegex(RuntimeError,'failed/invalid'):
            g.BudgetJournal(self.root,self.journal.deadline)

    def test_deadline_blocks_before_reservation_or_client_dispatch(self):
        self.journal.deadline=time.time()-1;client=FakeClient()
        with self.assertRaisesRegex(RuntimeError,'deadline'):self.journal.request(client,self.task,'interface',self.ph)
        self.assertFalse(client.calls);self.assertFalse(self.journal.path.exists())


class ExecuteTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name);self.ph=g.digest('frozen-phase')
    def test_check_never_reads_key_or_constructs_client(self):
        plan=fixture('interface')[3]
        with patch.object(g,'load_phase',return_value=(plan,self.ph,self.base)), \
             patch.object(g,'new_client',side_effect=AssertionError('credential/API'))as client:
            report=g.execute('/synthetic/reader-plan','interface',mode='check')
        self.assertEqual(report['api_calls'],0);self.assertEqual(report['logical_items'],4);client.assert_not_called()
    def test_smoke4_validlogical_outputs_even_when_all_scores0(self):
        plan=fixture('interface')[3];client=FakeClient(wire(0))
        with patch.object(g,'load_phase',return_value=(plan,self.ph,self.base)),patch.object(g,'new_client',return_value=client):
            report=g.execute('/synthetic/reader-plan','interface',mode='grade')
        self.assertEqual(report['api_calls'],4);self.assertEqual(report['valid_judge_outputs'],4)
        receipt=json.loads((self.base/'smoke_complete.json').read_text());self.assertTrue(receipt['passed'])
        self.assertEqual(len(g.rows(self.base/'interface_judgments.jsonl')),4)
    def test_formal_all_failed_keeps144rows_zero_without_judge(self):
        plan=fixture(fail_all=True)[3]
        with patch.object(g,'load_phase',return_value=(plan,self.ph,self.base)), \
             patch.object(g,'new_client',side_effect=AssertionError('no judge for reader failure'))as client:
            report=g.execute('/synthetic/reader-plan','formal',mode='grade')
        scored=g.rows(self.base/'formal_judgments.jsonl');self.assertEqual(len(scored),144)
        self.assertEqual(len({r['sample_id']for r in scored}),48)
        self.assertTrue(all(r['score']==0 and r['execution_failure']and not r['unresolved_judge']for r in scored))
        self.assertEqual(report['api_calls'],0);client.assert_not_called()
    def test_invalid_first_judge_stops_without_second_request_or_false_zero(self):
        plan=fixture('interface')[3];client=FakeClient(b'not-json')
        with patch.object(g,'load_phase',return_value=(plan,self.ph,self.base)),patch.object(g,'new_client',return_value=client):
            with self.assertRaisesRegex(RuntimeError,'incomplete'):g.execute('/synthetic/reader-plan','interface',mode='grade')
        scored=g.rows(self.base/'interface_judgments.jsonl');self.assertEqual(len(client.calls),1)
        self.assertEqual(len(scored),1);self.assertIsNone(scored[0]['score']);self.assertTrue(scored[0]['unresolved_judge'])
        self.assertEqual(scored[0]['judge_request_id'],1);self.assertFalse((self.base/'smoke_complete.json').exists())
    def test_exact_RO_alias_saves48_physical_judges_without_dropping144(self):
        plan=fixture()[3];client=FakeClient(wire(1))
        with patch.object(g,'load_phase',return_value=(plan,self.ph,self.base)),patch.object(g,'new_client',return_value=client):
            report=g.execute('/synthetic/reader-plan','formal',mode='grade')
        self.assertEqual(len(client.calls),96);self.assertEqual(report['complete_judgments'],144)
        scored=g.rows(self.base/'formal_judgments.jsonl')
        self.assertEqual(scored[1]['judge_request_id'],scored[2]['judge_request_id'])
        with patch.object(g,'load_phase',return_value=(plan,self.ph,self.base)), \
             patch.object(g,'new_client',side_effect=AssertionError('already settled')):
            # Exact durable scores do not consume the cap or call the API twice.
            report=g.execute('/synthetic/reader-plan','formal',mode='check')
        self.assertEqual(report['new_physical_requests'],0)
    def test_actual_reader_completion_schema_integrates_without_HTTP(self):
        from src.t039 import headroom_reader as reader
        from src.t039.test_headroom_reader import Fixture,FakeClient as ReaderFake,write
        fixture_=Fixture(self.base/'synthetic-headroom');manifest=fixture_.prepare()
        path=fixture_.root/'reader_plan.json';plan=dict(reader=dict(output_dir=str(fixture_.output)))
        write(path,plan);ph=reader.sha(path)
        freeze_path=reader.runtime.freeze_path(path);write(freeze_path,dict(synthetic_reader_freeze=True))
        for job in manifest['logical_requests']:
            if job['split']=='interface':
                reader._wire(fixture_.output,job,'interface',1,ph,manifest,
                    ReaderFake(fixture_.output),'http://127.0.0.1:8039/v1',300.,'synthetic-owned')
        reader._settled_rows(fixture_.output,'interface',ph,manifest)
        reader._save_once(fixture_.output/'smoke_complete.json',reader._stage_projection(fixture_.output,'interface',ph,manifest))
        adapters=[]
        for case in fixture_.cases:
            label=dict(sample_id=case['sample_id'],pdf_sha256=case['pdf_sha256'],
                question_sha256=case['question_sha256'],answer=0,answer_sha256=g.digest(0),evidence_pages_1based=[2])
            adapters.append(dict(adapt_native_label(case,label),sample_id=case['sample_id'],split=case['split']))
        write(fixture_.root/'native_label_adapters.jsonl',adapters,rows=True)
        public=fixture_.root/'public';public.mkdir();now=time.time()
        write(public/'study_start.json',dict(started_unix=now,deadline_unix=now+86400))
        with patch.object(g,'ART',fixture_.root),patch.object(g,'OUT',public), \
             patch.object(reader,'load_plan',return_value=(plan,ph,manifest)), \
             patch.object(g,'new_client',side_effect=AssertionError('No real judge')):
            bound=g.grading_inputs(path,'interface')
            self.assertEqual(len(bound['logical_items']),4)
            self.assertEqual(len(bound['physical_judgments']),4)
            self.assertTrue(all(t['sample']['answer']=='0'for t in bound['physical_judgments']))
            g.prepare(path,'interface')
            checked=g.execute(path,'interface',mode='check')
            self.assertEqual(checked['new_physical_requests'],4)
            self.assertEqual(bound['input_sha256'][str(freeze_path)],g.sha(freeze_path))
            write(freeze_path,dict(synthetic_reader_freeze='replaced'))
            with self.assertRaisesRegex(ValueError,'Frozen grading'):
                g.load_phase(path,'interface')

    def test_prepare_freeze_and_input_mutation_fail_closed(self):
        plan=fixture('interface')[3];plan['input_sha256']={}
        resource=self.base/'reader-completion.json';resource.write_text('original')
        plan['input_sha256'][str(resource)]=g.sha(resource)
        with patch.object(g,'ART',self.base),patch.object(g,'grading_inputs',return_value=plan), \
             patch.object(g,'source_paths',return_value=[Path(g.__file__).resolve(),g.EVALUATOR]):
            g.prepare('/synthetic/reader-plan','interface')
            g.load_phase('/synthetic/reader-plan','interface')
            resource.write_text('changed')
            with self.assertRaisesRegex(ValueError,'Frozen grading'):g.load_phase('/synthetic/reader-plan','interface')


if __name__=='__main__':
    unittest.main()
