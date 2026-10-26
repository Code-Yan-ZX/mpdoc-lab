"""Synthetic transport/identity tests only; no real credentials or model calls."""
from copy import deepcopy
from contextlib import nullcontext
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from src.t041 import grade as g


def wire(score=1,finish='stop'):
    return g.encoded(dict(model='gpt-6-luna',choices=[dict(finish_reason=finish,
        message=dict(content=json.dumps({'binary_correctness':score})))],
        usage=dict(prompt_tokens=12,completion_tokens=5,total_tokens=17)))


def fixture(split='formal',*,alias_cb=True,answer=0,failed=(),technical_failed=(),wire_failed=()):
    jobs=[];results={};adapters={};labels={}
    for i in range(g.CAPS[split]//3):
        sid=f'synthetic-{split}-{i}';question=f'What is the sum for fictional item{i}?'
        inp=dict(doc_id=f'{sid}.pdf',question=question)
        identity=dict(sample_id=sid,split=split,pdf_sha256=g.digest(['pdf',split,i]),question_sha256=g.digest(question))
        label=dict(identity,answer_sha256=g.digest(answer),input=dict(inp,answer=answer,evidence_pages=[2],answer_format='x',doc_type='x'))
        adapter=dict(identity,native_answer=answer,native_answer_sha256=g.digest(answer),
                     evaluator_answer=g.serialize_judge_answer(answer),serialization='identity string' if isinstance(answer,str) else 'explicit JSON serialization')
        labels[sid]=label;adapters[sid]=adapter
        for arm in ('A','B','C'):
            physical=f'{sid}:{"B" if alias_cb and arm=="C" else arm}'
            job=dict(identity,input=inp,job_id=f'{sid}:{arm}',arm=arm,
                     physical_request_id=g.digest(['request',physical]),request_sha256=g.digest(['request',physical]))
            fail=(i,arm) in failed;technical=(i,arm) not in technical_failed
            result=dict(job,execution_status='failed' if fail else 'success',technical_valid=technical,wire_valid=(i,arm)not in wire_failed,
                        predicted_answer='' if fail else '0',answer_type=None if fail else 'answer',
                        final_finish_reason='stop',response_sha256=g.digest(['response',physical]),response_path='/synthetic/reader.bin')
            jobs.append(job);results[job['job_id']]=result
    return jobs,results,adapters,labels


def plan_for(split='formal',**kwargs):
    jobs,results,adapters,labels=fixture(split,**kwargs)
    logical,tasks=g.build_tasks(jobs,results,adapters,split,labels)
    return dict(logical_items=logical,physical_judgments=tasks,deadline_unix=time.time()+1000,
                started_unix=time.time()-100,reader_plan_sha256=g.digest('reader'),
                prepared_manifest_sha256=g.digest('manifest'),reader_completion_sha256=g.digest('completion'),
                native_adapters_sha256=g.digest('adapters'),native_labels_sha256=g.digest('labels'),split=split)


class FakeClient:
    def __init__(self,body=None,status=200,error=None):
        self.body=wire()if body is None else body;self.status=status;self.error=error
        self.calls=[];self.options=[];self.closed=False;self.chat=Mock()
        self.chat.completions.with_raw_response.create=self.create
    def with_options(self,**options):self.options.append(options);return self
    def create(self,**payload):
        self.calls.append(payload)
        if self.error:raise self.error
        return Mock(status_code=self.status,http_response=Mock(content=self.body))
    def close(self):self.closed=True


class AdapterTests(unittest.TestCase):
    def test_native_zero_negative_zero_lists_and_strings_complete(self):
        for answer,expected in [(0,'0'),(-0.0,'-0.0'),([0,2,2,'x'],'[0, 2, 2, "x"]'),('"A"','"A"')]:
            jobs,_,adapters,labels=fixture('interface',answer=answer);job=jobs[0]
            sample=g.validate_adapter(adapters[job['sample_id']],job,labels[job['sample_id']])
            self.assertEqual(sample['answer'],expected)
            self.assertEqual(g.digest(adapters[job['sample_id']]['native_answer']),g.digest(answer))
    def test_native_identity_type_or_serialization_mutation_rejected(self):
        jobs,_,adapters,labels=fixture('interface');job=jobs[0];a=adapters[job['sample_id']];label=labels[job['sample_id']]
        for key,value in [('native_answer',0.0),('native_answer_sha256',g.digest('0')),
                          ('evaluator_answer','[0]'),('pdf_sha256',g.digest('other'))]:
            with self.subTest(key=key),self.assertRaises(ValueError):g.validate_adapter(dict(a,**{key:value}),job,label)
        changed=deepcopy(label);changed['input']['question']='different'
        with self.assertRaises(ValueError):g.validate_adapter(a,job,changed)
    def test_alias_requires_exact_response_and_full_target(self):
        plan=plan_for();self.assertEqual(len(plan['logical_items']),96);self.assertEqual(len(plan['physical_judgments']),64)
        first=plan['logical_items'][:3];self.assertEqual(first[1]['judge_key'],first[2]['judge_key'])
        self.assertNotEqual(first[0]['judge_key'],first[1]['judge_key'])
        self.assertEqual(len(plan_for(alias_cb=False)['physical_judgments']),96)
        jobs,results,adapters,labels=fixture('interface');job=jobs[0]
        a=adapters[job['sample_id']];r=results[job['job_id']]
        self.assertNotEqual(g.response_key(job,r,a),g.response_key(job,dict(r,response_sha256=g.digest('different')),a))
        self.assertNotEqual(g.response_key(job,r,a),g.response_key(job,r,dict(a,native_answer_sha256=g.digest('different'))))
    def test_full_fixed_denominator_and_all_arms_required(self):
        jobs,results,adapters,labels=fixture()
        for subset in (jobs[:-1],jobs[3:]):
            with self.assertRaisesRegex(ValueError,'complete fixed'):g.build_tasks(subset,results,adapters,'formal',labels)
        results.pop(jobs[0]['job_id'])
        with self.assertRaisesRegex(ValueError,'Missing/extra'):g.build_tasks(jobs,results,adapters,'formal',labels)
    def test_interface_format_and_execution_failures_allowed_wire_failure_not(self):
        fail=[(i,a)for i in range(2)for a in ('B','C')]
        plan=plan_for('interface',failed=fail)
        self.assertEqual(len(plan['logical_items']),6);self.assertEqual(len(plan['physical_judgments']),2)
        one=plan_for('interface',failed=fail+[(0,'A')],technical_failed=fail+[(0,'A')])
        self.assertEqual(sum(r['normal_completion']for r in one['logical_items']),1)
        with self.assertRaisesRegex(ValueError,'at least1'):
            plan_for('interface',failed=fail+[(0,'A'),(1,'A')])
        with self.assertRaisesRegex(ValueError,'HTTP envelope'):
            plan_for('interface',failed=[(0,'B')],technical_failed=[(0,'B')],wire_failed=[(0,'B')])
    def test_standing_payload_exact_prompt_and_settings(self):
        task=plan_for('interface')['physical_judgments'][0];payload=task['payload']
        self.assertEqual(payload['model'],'gpt-6-luna');self.assertEqual(payload['max_tokens'],512);self.assertEqual(payload['temperature'],0)
        self.assertIn('Ground Truth Answer: 0',payload['messages'][0]['content'])
        self.assertIn('Binary correctness (0-1)',payload['messages'][0]['content'])
        for settings in [('other',True,512,0),('gpt-6-luna',False,512,0),('gpt-6-luna',True,513,0),('gpt-6-luna',True,512,.1)]:
            with self.assertRaises(ValueError):g.validate_settings(*settings)


class WireTests(unittest.TestCase):
    def test_json_binary_not_boolean_and_normal_finish(self):
        for score in (0,1,0.,1.):self.assertTrue(g.inspect_wire(wire(score),200)['valid'])
        for score in (True,False,'1',None,2):self.assertFalse(g.inspect_wire(wire(score),200)['valid'])
        for body in (b'not json',g.encoded({'choices':[]})):
            self.assertFalse(g.inspect_wire(body,200)['valid'])
        self.assertFalse(g.inspect_wire(wire(),500)['valid']);self.assertFalse(g.inspect_wire(wire(finish='length'),200)['valid'])
    def test_duplicate_json_field_rejected(self):
        value=json.loads(wire());value['choices'][0]['message']['content']='{"binary_correctness":1,"binary_correctness":0}'
        self.assertFalse(g.inspect_wire(g.encoded(value),200)['valid'])
    def test_swallowed_evaluator_exception_zero_is_invalid(self):
        task=plan_for('interface')['physical_judgments'][0]
        class Broken:
            def create(self,**kw):raise RuntimeError('synthetic failure')
        raw=g.evaluate(task['sample'],task['prediction'],Broken());self.assertEqual(raw['score'],0)
        self.assertFalse(g.valid_evaluation(raw,task,g.inspect_wire(b'not json',200)))
    def test_valid_binary_wire_still_requires_exact_target(self):
        task=plan_for('interface')['physical_judgments'][0]
        class Zero:
            def create(self,**kw):return g.objectify(json.loads(wire(0)))
        raw=g.evaluate(task['sample'],task['prediction'],Zero())
        self.assertTrue(g.valid_evaluation(raw,task,g.inspect_wire(wire(0),200)))
        self.assertFalse(g.valid_evaluation(dict(raw,ground_truth='replaced'),task,g.inspect_wire(wire(0),200)))


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.deadline=time.time()+1000;self.journal=g.BudgetJournal(self.root,self.deadline)
        self.task=plan_for('interface')['physical_judgments'][0];self.ph=g.digest('phase')
    def test_raw_before_parse_and_sdk_retry_zero(self):
        client=FakeClient();original=g.inspect_wire
        def inspect(body,status):
            self.assertEqual((self.root/'raw/judge-0001.response.bin').read_bytes(),body)
            return original(body,status)
        with patch.object(g,'inspect_wire',side_effect=inspect):self.journal.request(client,self.task,'interface',self.ph)
        self.assertEqual(client.options[0]['max_retries'],0);self.assertLessEqual(client.options[0]['timeout'],600)
    def test_successful_durable_replay_never_reissues(self):
        client=FakeClient();self.journal.request(client,self.task,'interface',self.ph)
        wrapper=g.StandingWrapper(g.BudgetJournal(self.root,self.deadline),self.task,'interface',self.ph)
        self.assertEqual(g.evaluate(self.task['sample'],self.task['prediction'],wrapper)['score'],1)
        self.assertEqual(len(client.calls),1)
    def test_unknown_start_blocks_reentry(self):
        self.journal.request(FakeClient(),self.task,'interface',self.ph);events=g.rows(self.journal.path)
        self.journal.anchor.unlink();self.journal.path.write_bytes(g.encoded(events[0])+b'\n')
        with self.assertRaisesRegex(RuntimeError,'Unknown physical'):g.BudgetJournal(self.root,self.deadline)
    def test_truncation_reset_and_raw_tamper_rejected(self):
        self.journal.request(FakeClient(),self.task,'interface',self.ph);body=self.journal.path.read_bytes()
        self.journal.path.write_bytes(b'')
        with self.assertRaisesRegex(ValueError,'truncated/reset'):g.BudgetJournal(self.root,self.deadline)
        self.journal.path.write_bytes(body);(self.root/'raw/judge-0001.response.bin').write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError,'wire differs'):g.BudgetJournal(self.root,self.deadline)
    def test_transport_invalid_json_and_length_block_without_fake_zero(self):
        for name,client in [('transport',FakeClient(error=TimeoutError())),('json',FakeClient(b'invalid')),('length',FakeClient(wire(finish='length')))]:
            with self.subTest(name=name):
                journal=g.BudgetJournal(self.root/name,self.deadline)
                try:journal.request(client,self.task,'interface',self.ph)
                except RuntimeError:pass
                self.assertEqual(len(client.calls),1)
                with self.assertRaisesRegex(RuntimeError,'failed/invalid'):g.BudgetJournal(self.root/name,self.deadline)
    def test_shared114_cap_and_each_split_cap(self):
        client=FakeClient();i=0
        for split,n in g.CAPS.items():
            for _ in range(n):
                self.journal.request(client,dict(self.task,judge_key=g.digest(['physical',i])),split,self.ph);i+=1
        self.assertEqual(i,114)
        for split in g.CAPS:
            with self.assertRaisesRegex(ValueError,'budget exhausted'):
                self.journal.request(client,dict(self.task,judge_key=g.digest(['extra',split])),split,self.ph)
        self.assertEqual(len(client.calls),114)
    def test_settings_deadline_reset_and_expiry_before_reservation(self):
        client=FakeClient();bad=deepcopy(self.task);bad['payload']['max_tokens']=513;bad['payload_sha256']=g.digest(bad['payload'])
        with self.assertRaises(ValueError):self.journal.request(client,bad,'interface',self.ph)
        self.assertFalse(client.calls)
        self.journal.request(client,self.task,'interface',self.ph)
        with self.assertRaisesRegex(ValueError,'deadline cannot move'):g.BudgetJournal(self.root,self.deadline+1)
        empty=g.BudgetJournal(self.root/'expired',time.time()-1)
        with self.assertRaisesRegex(RuntimeError,'deadline'):empty.request(client,dict(self.task,judge_key=g.digest('new')),'interface',self.ph)
        self.assertFalse(empty.path.exists())
    def test_total_wall_timeout_and_late_wire_never_valid(self):
        class Slow(FakeClient):
            def create(self,**payload):
                self.calls.append(payload);time.sleep(.06)
                return Mock(status_code=200,http_response=Mock(content=wire(0)))
        self.journal.deadline=time.time()+.02
        with self.assertRaisesRegex(RuntimeError,'transport failed/unknown'):self.journal.request(Slow(),self.task,'interface',self.ph)
        with self.assertRaisesRegex(RuntimeError,'failed/invalid'):g.BudgetJournal(self.root,self.journal.deadline)
        journal=g.BudgetJournal(self.root/'late',time.time()+.01)
        with patch.object(g,'total_wall_timeout',return_value=nullcontext()):
            with self.assertRaisesRegex(RuntimeError,'after absolute deadline'):journal.request(Slow(),self.task,'interface',self.ph)
        self.assertEqual((journal.directory/'raw/judge-0001.response.bin').read_bytes(),wire(0))


class ExecuteTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.base=Path(self.tmp.name);self.ph=g.digest('phase')
    def run_fake(self,plan,split,client,mode='grade'):
        with patch.object(g,'load_phase',return_value=(plan,self.ph,self.base)),patch.object(g,'new_client',return_value=client):
            return g.execute('/synthetic/reader-plan',split,mode=mode)
    def test_check_never_reads_credentials_or_constructs_client(self):
        with patch.object(g,'load_phase',return_value=(plan_for('interface'),self.ph,self.base)),patch.object(g,'new_client',side_effect=AssertionError('credentials'))as client:
            report=g.execute('/synthetic/reader-plan','interface',mode='check')
        self.assertEqual(report['api_calls'],0);self.assertEqual(report['logical_items'],6);client.assert_not_called()
    def test_smoke_two_valid_judges_four_execution_overlays_pass_no_accuracy_gate(self):
        failed=[(i,a)for i in range(2)for a in ('B','C')];client=FakeClient(wire(0));plan=plan_for('interface',failed=failed)
        report=self.run_fake(plan,'interface',client)
        self.assertEqual(report['valid_judge_outputs'],2);self.assertEqual(report['execution_failure_zero_overlays'],4)
        receipt=json.loads((self.base/'smoke_complete.json').read_text());self.assertTrue(receipt['passed'])
        self.assertTrue(g.valid_smoke_receipt(receipt,plan_sha=plan['reader_plan_sha256'],manifest_sha=plan['prepared_manifest_sha256'],completion_sha=plan['reader_completion_sha256']))
        self.assertEqual(len(g.rows(self.base/'interface_judgments.jsonl')),6);self.assertEqual(len(client.calls),2)
    def test_smoke_one_normal_and_five_schema_failures_pass_with_five_overlays(self):
        failed=[(i,a)for i in range(2)for a in ('A','B','C')if(i,a)!=(0,'A')]
        client=FakeClient(wire(0));plan=plan_for('interface',failed=failed,technical_failed=failed)
        report=self.run_fake(plan,'interface',client)
        receipt=json.loads((self.base/'smoke_complete.json').read_text())
        self.assertTrue(receipt['passed']);self.assertEqual(receipt['wire_valid_items'],6)
        self.assertEqual(receipt['technical_valid_items'],1);self.assertEqual(receipt['normal_execution_count'],1)
        self.assertEqual(receipt['execution_failure_zero_overlays'],5);self.assertEqual(receipt['valid_judge_outputs'],1)
        self.assertEqual(len(client.calls),1);self.assertEqual(len(g.rows(self.base/'interface_judgments.jsonl')),6)
    def test_formal_all_failed_retains96_and32_cases_without_judges(self):
        failed=[(i,a)for i in range(32)for a in ('A','B','C')];plan=plan_for(failed=failed)
        with patch.object(g,'load_phase',return_value=(plan,self.ph,self.base)),patch.object(g,'new_client',side_effect=AssertionError('no API')):
            report=g.execute('/synthetic/reader-plan','formal',mode='grade')
        scored=g.rows(self.base/'formal_judgments.jsonl');self.assertEqual(len(scored),96);self.assertEqual(len({r['sample_id']for r in scored}),32)
        self.assertTrue(all(r['score']==0 and r['execution_failure'] and not r['unresolved_judge']for r in scored));self.assertEqual(report['api_calls'],0)
    def test_invalid_judge_stops_incomplete_not_zero_and_never_marker(self):
        client=FakeClient(b'invalid')
        with self.assertRaisesRegex(RuntimeError,'incomplete'):self.run_fake(plan_for('interface'),'interface',client)
        scored=g.rows(self.base/'interface_judgments.jsonl');self.assertEqual(len(client.calls),1)
        self.assertIsNone(scored[0]['score']);self.assertTrue(scored[0]['unresolved_judge']);self.assertFalse((self.base/'smoke_complete.json').exists())
    def test_CB_alias_physical_judge_reuse_preserves_full96(self):
        client=FakeClient();plan=plan_for();report=self.run_fake(plan,'formal',client)
        self.assertEqual(len(client.calls),64);self.assertEqual(report['complete_judgments'],96)
        scored=g.rows(self.base/'formal_judgments.jsonl');self.assertEqual(scored[1]['judge_request_id'],scored[2]['judge_request_id'])
        with patch.object(g,'load_phase',return_value=(plan,self.ph,self.base)),patch.object(g,'new_client',side_effect=AssertionError('reissue')):
            replay=g.execute('/synthetic/reader-plan','formal',mode='check')
        self.assertEqual(replay['new_physical_requests'],0)
    def test_dev_completion_uses_own_marker_and_split_cap(self):
        client=FakeClient();report=self.run_fake(plan_for('dev'),'dev',client)
        self.assertEqual(report['logical_items'],12);self.assertTrue((self.base/'dev_complete.json').exists());self.assertFalse((self.base/'formal_complete.json').exists())
    def test_freeze_rejects_source_resource_mutation(self):
        plan=plan_for('interface');resource=self.base/'reader-freeze.json';resource.write_text('original');plan['input_sha256']={str(resource):g.sha(resource)}
        with patch.object(g,'ART',self.base),patch.object(g,'grading_inputs',return_value=plan),patch.object(g,'source_paths',return_value=[Path(g.__file__).resolve(),g.EVALUATOR]):
            g.prepare('/synthetic/reader-plan','interface');g.load_phase('/synthetic/reader-plan','interface');resource.write_text('changed')
            with self.assertRaisesRegex(ValueError,'Frozen grading'):g.load_phase('/synthetic/reader-plan','interface')
    def test_actual_runner_completion_and_reader_freeze_integrate_cpu_only(self):
        from src.t041 import runner
        from src.t041.test_runner import Fixture,write
        fixture_=Fixture();fixture_.setUp();self.addCleanup(fixture_.doCleanups)
        now=time.time();fixture_.plan['config'].update(started_unix=now-10,deadline_unix=now-10+28800)
        fixture_.make_native0_alias('synthetic-04')
        for job in fixture_.jobs('interface'):
            if job['arm']=='C' and not job['source_binding_eligible']:continue
            fixture_.wire(job)
        runner._settled_rows(fixture_.output,'interface',fixture_.ph,fixture_.manifest)
        marker=runner._stage_projection(fixture_.output,'interface',fixture_.ph,fixture_.manifest)
        runner._save_once(fixture_.output/'smoke_complete.json',marker)
        adapters=[];labels=[]
        for job in fixture_.manifest['jobs'][::3]:
            identity={k:job[k]for k in ('sample_id','split','pdf_sha256','question_sha256')}
            labels.append(dict(identity,answer_sha256=g.digest(0),input=dict(job['input'],answer=0,evidence_pages=[1],answer_format='x',doc_type='x')))
            adapters.append(dict(identity,native_answer=0,native_answer_sha256=g.digest(0),evaluator_answer='0',serialization='explicit JSON serialization'))
        for path,values in [('labels.jsonl',labels),('native_label_adapters.jsonl',adapters)]:
            (fixture_.root/path).write_bytes(b''.join(g.encoded(value)+b'\n'for value in values))
        public=fixture_.root/'public';public.mkdir()
        write(public/'study_start.json',dict(started_unix=now-10,deadline_unix=now-10+28800))
        original_hashes={name:g.sha(fixture_.root/name)for name in ('labels.jsonl','native_label_adapters.jsonl')}
        with patch.object(g,'ART',fixture_.root),patch.object(g,'SOURCE_ART',fixture_.root),patch.object(g,'ORIGINAL_GT_SHA256',original_hashes), \
             patch.object(g,'OUT',public),patch.object(g,'new_client',side_effect=AssertionError('API')):
            bound=g.grading_inputs(fixture_.path,'interface')
            self.assertEqual(len(bound['logical_items']),6);self.assertEqual(len(bound['physical_judgments']),5)
            freeze=runner.runtime.freeze_path(fixture_.path)
            self.assertEqual(bound['input_sha256'][str(freeze)],g.sha(freeze))
            g.prepare(fixture_.path,'interface')
            self.assertEqual(g.execute(fixture_.path,'interface',mode='check')['new_physical_requests'],5)
            write(freeze,dict(synthetic='replaced'))
            with self.assertRaisesRegex(ValueError,'Frozen grading'):g.load_phase(fixture_.path,'interface')


if __name__=='__main__':unittest.main()
