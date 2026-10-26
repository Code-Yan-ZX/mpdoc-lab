"""CPU-only frozen-input, fake-wire and budget regression tests for T041."""
import base64
from contextlib import ExitStack
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from src.t041 import runner as r
from src.t041 import program

PNG=base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl6UV8AAAAASUVORK5CYII=')


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(r.encoded(value)+b'\n');return path


def response(content='<answer>10</answer>',finish='stop'):
    return r.encoded(dict(model='docmemo-model',choices=[dict(finish_reason=finish,message=dict(content=content))],
                          usage=dict(prompt_tokens=100,completion_tokens=10,total_tokens=110)))


class FakeResponse:
    def __init__(self,body,status=200):self.content=body;self.status_code=status


class FakeClient:
    def __init__(self,body=None,error=None):self.body=body or response();self.error=error;self.calls=[]
    def post(self,url,**kwargs):
        self.calls.append((url,kwargs))
        if self.error:raise self.error
        return FakeResponse(self.body)
    def __enter__(self):return self
    def __exit__(self,*_):pass


def program_result(content,arm,tokens):
    try:raw=json.loads(content)
    except ValueError:
        return dict(status='execution_failed',technical_valid=False,error_code='invalid_json')
    if raw.get('synthetic_failure'):
        return dict(status='execution_failed',technical_valid=True,error_code='unit_mismatch')
    return dict(status='normal',technical_valid=True,predicted_answer='10',answer_type='answer',
                error_code=None,program=raw,value='10',unit_check={},source_refs=[])


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.output=self.root/'reader';self.output.mkdir()
        self.runtime_dir=self.root/'runtime';self.runtime_dir.mkdir()
        self.protocol=write(self.root/'protocol.md',{'synthetic':True})
        self.amendments=[write(self.root/name.name,{'synthetic':'amendment'}) for name in r.runtime.AMENDMENTS]
        stack=ExitStack();self.addCleanup(stack.close)
        stack.enter_context(patch.object(r.runtime,'RUNTIME_DIR',self.runtime_dir))
        stack.enter_context(patch.object(r.runtime,'ARTIFACT_DIR',self.root))
        stack.enter_context(patch.object(r.runtime,'AMENDMENTS',tuple(self.amendments)))
        stack.enter_context(patch.object(program,'execute_response',side_effect=program_result))
        self.manifest=dict(schema_version=1,experiment='T041',rules=r.RULES,rules_sha256=r.RULES_SHA256,
             prepared_manifest_path=str(self.output/'prepared_manifest.json'),
             instructions={a:f'Synthetic fixed {a} instruction.' for a in ('A','B','C')},jobs=[],
             source_sha256={str(Path(m).resolve()):r.sha(m) for m in (r.__file__,r.runtime.__file__,program.__file__)},
             input_sha256={})
        for i in range(38):
            sid=f'synthetic-{i:02d}';question=f'Calculate the synthetic difference for {i}.'
            pdf=r.digest(['synthetic pdf',i]);split='dev' if i<4 else ('interface' if i<6 else 'formal')
            index=write(self.root/'native'/(sid+'.json'),dict(sample_id=sid,pdf_sha256=pdf,tokens={'synthetic':dict(raw='10',value='10')}))
            self.manifest['input_sha256'][str(index)]=r.sha(index)
            rest=[dict(type='text',text='Physical PDF page 1; image size (1, 1).'),
                  dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(PNG).decode(),detail='high'))]
            common=r.encoded(dict(question=question,native='Synthetic original span.')).decode()
            for arm in ('A','B','C'):
                payload=dict(model='docmemo-model',messages=[dict(role='user',content=[dict(type='text',
                    text=self.manifest['instructions'][arm]+'\nINPUT:\n'+common)]+rest)],max_tokens=8192,
                    temperature=.1,top_p=.001,seed=40001,chat_template_kwargs=dict(enable_thinking=False))
                pp=self.output/'payloads'/(sid+':'+arm+'.json');pp.parent.mkdir(exist_ok=True)
                pp.write_bytes(r.encoded(payload));ps=r.sha(pp);self.manifest['input_sha256'][str(pp)]=ps
                self.manifest['jobs'].append(dict(job_id=sid+':'+arm,sample_id=sid,split=split,arm=arm,seed=40001,
                    prompt_arm=arm,execution_arm=arm,source_binding_eligible=True,
                    input=dict(question=question,doc_id=f'synthetic-{i}.pdf'),pdf_sha256=pdf,question_sha256=r.digest(question),
                    pages_for_qa=[1],payload_path=str(pp),request_sha256=ps,physical_request_id=ps,
                    source_index_path=str(index),source_index_sha256=r.sha(index),
                    common_source_text_sha256=hashlib.sha256(common.encode()).hexdigest(),common_rest_sha256=r.digest(rest),
                    image_measurements=[dict(page=1,width=1,height=1,dpi=150,pdf_sha256=pdf,
                        sha256=hashlib.sha256(PNG).hexdigest(),visual_tokens=256)],
                    budget=dict(image_count=1,source_text_tokens=30,text_tokens=100,visual_tokens=256,
                                input_tokens=355,output_token_ceiling=8192)))
        self.path=self.root/'plan.json'
        self.plan=dict(schema_version=1,experiment='T041',config=dict(r.runtime.FIXED,gpu_id=1,runtime_dir=str(self.runtime_dir),
            artifact_dir=str(self.root),started_unix=time.time()-10,deadline_unix=time.time()+1000,
            completion_marker='generation_complete.json'),protocol=dict(path=str(self.protocol),sha256=r.sha(self.protocol)),
            amendments=[dict(path=str(p),sha256=r.sha(p)) for p in self.amendments],
            reader=dict(output_dir=str(self.output),prepared_manifest_path=self.manifest['prepared_manifest_path'],
                        prepared_manifest_sha256=None))
        self.freeze()

    def freeze(self):
        mp=write(self.manifest['prepared_manifest_path'],self.manifest)
        self.plan['reader']['prepared_manifest_sha256']=r.sha(mp);write(self.path,self.plan)
        self.ph=r.sha(self.path)
        frozen=dict(schema_version=1,experiment='T041',plan_sha256=self.ph,
            sources=dict(self.manifest['source_sha256'],**{str(p):r.sha(p) for p in [self.protocol,*self.amendments]}),
            resources=dict(self.manifest['input_sha256'],**{str(mp):r.sha(mp)}))
        write(r.runtime.freeze_path(self.path),frozen)

    def jobs(self,split):return [j for j in self.manifest['jobs'] if j['split']==split]

    def wire(self,job,content=None,attempt=1,client=None):
        if content is None:content='<answer>10</answer>' if job['arm']=='A' else '{"program": {"literal":"10"}}'
        return r._wire(self.output,job,job['split'],attempt,self.ph,self.manifest,
                       client or FakeClient(response(content)),r.runtime.ENDPOINT,300.,'synthetic-owned-session')

    def make_native0_alias(self,sample_id):
        jobs=[j for j in self.manifest['jobs'] if j['sample_id']==sample_id]
        index=Path(jobs[0]['source_index_path']);value=r._read(index);value['tokens']={};write(index,value)
        self.manifest['input_sha256'][str(index)]=r.sha(index)
        arms={j['arm']:j for j in jobs}
        for job in jobs:
            job.update(source_binding_eligible=False,source_index_sha256=r.sha(index))
        arms['C'].update(prompt_arm='B',execution_arm='B',payload_path=arms['B']['payload_path'],
                         request_sha256=arms['B']['request_sha256'],physical_request_id=arms['B']['physical_request_id'])
        self.freeze()
        return arms

    def smoke(self,semantic_failures=False):
        for job in self.jobs('interface'):
            content='{"synthetic_failure":true}' if semantic_failures and job['arm']!='A' else None
            self.wire(job,content)
        r._settled_rows(self.output,'interface',self.ph,self.manifest)
        marker=r._stage_projection(self.output,'interface',self.ph,self.manifest)
        r._save_once(self.output/'smoke_complete.json',marker)
        normal=marker['normal_logical_completions']
        write(self.root/'grading/smoke_complete.json',dict(passed=True,reader_plan_sha256=self.ph,
            prepared_manifest_sha256=r._manifest_hash(self.manifest),smoke_completion_sha256=r.sha(self.output/'smoke_complete.json'),
            logical_items=6,wire_valid_items=6,technical_valid_items=marker['technical_valid_items'],valid_judge_outputs=normal,execution_failure_zero_overlays=6-normal,
            evaluator_sha256=r.EVALUATOR_SHA256,model='gpt-6-luna'))
        return marker


class FrozenInputTests(Fixture):
    def test_check_keeps114_distinct_payloads_and_performs_no_external_operation(self):
        with patch('httpx.Client',side_effect=AssertionError('HTTP')), \
             patch.object(r.runtime,'gpu_snapshot',side_effect=AssertionError('GPU')), \
             patch.object(r.runtime.subprocess,'Popen',side_effect=AssertionError('launch')):
            plan,ph,manifest=r.load_plan(self.path)
        self.assertEqual(ph,self.ph);self.assertEqual(len(manifest['jobs']),114)
        self.assertEqual(len({j['request_sha256'] for j in manifest['jobs']}),114)

    def test_same_source_and_prompt_decode_are_enforced(self):
        for field,value in (('seed',2),('pages_for_qa',[2]),('common_source_text_sha256','0'*64),
                            ('common_rest_sha256','0'*64),('source_index_sha256','0'*64)):
            m=deepcopy(self.manifest);m['jobs'][0][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):r.validate_manifest(m,verify_payloads=True)
        job=self.manifest['jobs'][0];path=Path(job['payload_path']);payload=json.loads(path.read_bytes())
        payload['messages'][0]['content'][0]['text']+=' answer leak'
        path.write_bytes(r.encoded(payload))
        with self.assertRaisesRegex(ValueError,'wire SHA'):r._payload(job,self.manifest)

    def test_budget_source_limit_and_total_context_are_separate(self):
        m=deepcopy(self.manifest)
        for job in m['jobs']:
            job['budget'].update(source_text_tokens=49152,text_tokens=50000,input_tokens=50255)
        r.validate_manifest(m,verify_payloads=False)
        for update in (dict(source_text_tokens=49153,text_tokens=50000),dict(input_tokens=131072),dict(visual_tokens=65537)):
            bad=deepcopy(m);bad['jobs'][0]['budget'].update(update)
            with self.assertRaises(ValueError):r.validate_manifest(bad,verify_payloads=False)

    def test_native0_only_C_aliases_complete_B_payload_and_reuses_actual_wire(self):
        arms=self.make_native0_alias('synthetic-04')
        r.validate_manifest(self.manifest,verify_payloads=True)
        self.assertEqual(len(r._physical_map(self.manifest)),113)
        self.wire(arms['B'])
        rows=r._settled_rows(self.output,'interface',self.ph,self.manifest)
        b,c=rows[arms['B']['job_id']],rows[arms['C']['job_id']]
        self.assertEqual(b['response_sha256'],c['response_sha256'])
        self.assertEqual(b['request_id'],c['request_id'])
        self.assertTrue(b['physical_request']);self.assertFalse(c['physical_request'])
        self.assertEqual(c['source_job_id'],b['job_id']);self.assertEqual(c['execution_arm'],'B')
        self.assertFalse(c['source_binding_eligible'])
        self.assertEqual(len(r._rows(self.output/'requests.jsonl')),2)

    def test_nonzero_C_and_native0_flags_cannot_forge_fallback(self):
        for mutation in ('nonzero_false','native0_unaliased','nonzero_alias'):
            m=deepcopy(self.manifest);a,b,c=m['jobs'][:3]
            if mutation=='nonzero_false':
                for j in (a,b,c):j['source_binding_eligible']=False
                c.update(prompt_arm='B',execution_arm='B')
            elif mutation=='native0_unaliased':
                # Exposed input remains nonempty, so the early availability guard rejects it.
                c.update(prompt_arm='B',execution_arm='B',source_binding_eligible=False)
            else:
                c.update(payload_path=b['payload_path'],request_sha256=b['request_sha256'],physical_request_id=b['physical_request_id'])
            with self.subTest(mutation=mutation),self.assertRaises(ValueError):r.validate_manifest(m,verify_payloads=True)

    def test_resource_or_source_replacement_blocks_load(self):
        index=Path(self.manifest['jobs'][0]['source_index_path']);index.write_text('{"replaced":true}')
        with self.assertRaisesRegex(ValueError,'SHA differs'):r.load_plan(self.path)


class WireTests(Fixture):
    def test_exact_wire_is_persisted_before_parse_and_has_usage_metadata(self):
        job=self.jobs('interface')[0];client=FakeClient()
        original=r.normal_response
        def parsed(body,status,j):
            self.assertTrue(list((self.output/'raw').glob('*.response.bin')))
            return original(body,status,j)
        with patch.object(r,'normal_response',side_effect=parsed):end=self.wire(job,client=client)
        self.assertEqual(client.calls[0][1]['content'],Path(job['payload_path']).read_bytes())
        self.assertNotIn('json',client.calls[0][1]);self.assertEqual(end['usage']['total_tokens'],110)
        self.assertTrue(end['technical_valid']);self.assertEqual(end['final_finish_reason'],'stop')
        self.assertEqual(len(r.checked_journal(self.output,self.ph,self.manifest)[0]),1)

    def test_unknown_transport_and_partial_reservation_block_reentry(self):
        job=self.jobs('interface')[0]
        with self.assertRaisesRegex(RuntimeError,'Unknown HTTP'):
            self.wire(job,client=FakeClient(error=TimeoutError('synthetic unknown')))
        with self.assertRaisesRegex(ValueError,'Unknown HTTP'):r.checked_journal(self.output,self.ph,self.manifest)
        rows=r._rows(self.output/'requests.jsonl');write(self.output/'saved.json',rows)
        (self.output/'requests.jsonl').write_bytes(r.encoded(rows[0])+b'\n')
        with self.assertRaisesRegex(ValueError,'Unsettled HTTP'):r.checked_journal(self.output,self.ph,self.manifest)

    def test_total_wall_deadline_records_unknown_and_never_retries(self):
        class Slow(FakeClient):
            def post(self,*a,**kw):time.sleep(.05);return FakeResponse(response())
        job=self.jobs('interface')[0]
        with self.assertRaisesRegex(RuntimeError,'Unknown HTTP'):
            r._wire(self.output,job,'interface',1,self.ph,self.manifest,Slow(),r.runtime.ENDPOINT,.005,'owned')
        self.assertEqual(r._rows(self.output/'requests.jsonl')[-1]['outcome'],'unknown')

    def test_abort_before_reservation_and_unknown_journal_never_call_http(self):
        abort=threading.Event();abort.set();client=FakeClient();job=self.jobs('interface')[0]
        with self.assertRaisesRegex(RuntimeError,'before reservation'):
            r._wire(self.output,job,'interface',1,self.ph,self.manifest,client,r.runtime.ENDPOINT,300,'owned',abort=abort)
        self.assertEqual(client.calls,[]);self.assertFalse((self.output/'requests.jsonl').exists())

    def test_interface_format_failure_is_complete_zero_and_no_retry_permitted(self):
        job=self.jobs('interface')[0]
        self.wire(job,'malformed tags')
        rows=r._settled_rows(self.output,'interface',self.ph,self.manifest)
        self.assertEqual(rows[job['job_id']]['execution_status'],'failed')
        self.assertTrue(rows[job['job_id']]['wire_valid'])
        self.assertFalse(rows[job['job_id']]['technical_valid'])
        self.assertFalse(rows[job['job_id']]['technical_retryable'])
        self.wire(job,'malformed tags',2)
        with self.assertRaisesRegex(ValueError,'single attempt'):r.checked_journal(self.output,self.ph,self.manifest)

    def test_semantic_program_failure_is_valid_format_and_cannot_retry(self):
        job=[j for j in self.jobs('interface') if j['arm']=='C'][0]
        self.wire(job,'{"synthetic_failure":true}')
        rows=r._settled_rows(self.output,'interface',self.ph,self.manifest)
        self.assertTrue(rows[job['job_id']]['technical_valid']);self.assertEqual(rows[job['job_id']]['execution_status'],'failed')
        self.wire(job,'{"synthetic_failure":true}',2)
        with self.assertRaisesRegex(ValueError,'single attempt'):r.checked_journal(self.output,self.ph,self.manifest)

    def test_journal_tampering_raw_usage_or_phase_is_detected(self):
        self.wire(self.jobs('interface')[0]);events=r._rows(self.output/'requests.jsonl')
        for key,value in (('usage',{}),('technical_valid',False),('final_finish_reason','length')):
            rows=deepcopy(events);rows[-1][key]=value
            (self.output/'requests.jsonl').write_bytes(b''.join(r.encoded(x)+b'\n' for x in rows))
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'metadata differs'):
                r.checked_journal(self.output,self.ph,self.manifest)


class StageTests(Fixture):
    def test_real_dispatch_retains_five_format_failures_and_advances_with_one_normal_judge(self):
        class OnceNormal(FakeClient):
            def post(inner,url,**kw):
                inner.calls.append((url,kw))
                return FakeResponse(response() if len(inner.calls)==1 else response('malformed output'))
        client=OnceNormal()
        with patch('httpx.Client',return_value=client),patch.object(r,'_owned_service',return_value=(300.,'owned')):
            marker=r.execute(self.path,'interface')
        self.assertEqual(len(client.calls),6)
        self.assertEqual((marker['wire_valid_items'],marker['technical_valid_items'],marker['normal_logical_completions']),(6,1,1))
        write(self.root/'grading/smoke_complete.json',dict(passed=True,reader_plan_sha256=self.ph,
            prepared_manifest_sha256=r._manifest_hash(self.manifest),smoke_completion_sha256=r.sha(self.output/'smoke_complete.json'),
            logical_items=6,wire_valid_items=6,technical_valid_items=1,normal_execution_count=1,
            valid_judge_outputs=1,execution_failure_zero_overlays=5,evaluator_sha256=r.EVALUATOR_SHA256,model='gpt-6-luna'))
        self.assertEqual(r.stage_preconditions(self.output,'dev',self.ph,self.manifest)['split'],'dev')

    def test_known_bad_API_envelope_stops_without_retry(self):
        class BadHTTP(FakeClient):
            def post(inner,url,**kw):
                inner.calls.append((url,kw));return FakeResponse(response(),500)
        client=BadHTTP()
        with patch('httpx.Client',return_value=client),patch.object(r,'_owned_service',return_value=(300.,'owned')):
            with self.assertRaisesRegex(ValueError,'API envelope'):r.execute(self.path,'interface')
            with self.assertRaisesRegex(ValueError,'Prior API envelope'):r.execute(self.path,'interface')
        self.assertEqual(len(client.calls),1)

    def test_no_formal_http_before_complete_dev_even_with_valid_smoke(self):
        self.smoke()
        with patch('httpx.Client',side_effect=AssertionError('must not open HTTP')), \
             patch.object(r,'_owned_service',side_effect=AssertionError('no formal service adoption')):
            with self.assertRaises(FileNotFoundError):r.execute(self.path,'formal')
        self.assertFalse(any(e['split']=='formal'for e in r._rows(self.output/'requests.jsonl')))

    def test_smoke_semantic_failures_remain_zero_without_blocking_technical_gate(self):
        smoke=self.smoke(semantic_failures=True)
        self.assertEqual((smoke['technical_valid_items'],smoke['normal_logical_completions']),(6,2))
        value=r.stage_preconditions(self.output,'dev',self.ph,self.manifest)
        self.assertEqual(value['split'],'dev')
        with self.assertRaisesRegex((ValueError,FileNotFoundError),'dev_complete|complete12'):
            r.stage_preconditions(self.output,'formal',self.ph,self.manifest)

    def test_all_dev_and_formal_outcomes_retained_and_no_repeat_generation_on_resume(self):
        self.smoke();r.stage_preconditions(self.output,'dev',self.ph,self.manifest)
        for job in self.jobs('dev'):
            self.wire(job,'malformed')
        r._settled_rows(self.output,'dev',self.ph,self.manifest)
        dev=r._stage_projection(self.output,'dev',self.ph,self.manifest)
        r._save_once(self.output/'dev_complete.json',dev)
        self.assertEqual((dev['expected_logical_requests'],dev['failed_logical_completions']),(12,12))
        r.stage_preconditions(self.output,'formal',self.ph,self.manifest)
        for job in self.jobs('formal'):
            self.wire(job,'malformed')
        r._settled_rows(self.output,'formal',self.ph,self.manifest)
        marker=r._stage_projection(self.output,'formal',self.ph,self.manifest)
        self.assertEqual(marker['expected_logical_requests'],96)
        self.assertEqual(marker['failed_logical_completions'],96)
        r._save_once(self.output/'formal_complete.json',marker)
        # Crash recovery after the formal marker only writes the cleanup marker.
        with patch.object(r,'_owned_service',side_effect=AssertionError('no new service adoption')), \
             patch('httpx.Client',side_effect=AssertionError('no HTTP')):
            returned=r.execute(self.path,'formal')
        self.assertEqual(returned,marker)
        self.assertTrue((self.runtime_dir/'generation_complete.json').exists())
        self.assertEqual(len(r.collect_results(self.output,self.ph,self.manifest)),114)

    def test_complete_smoke_can_resume_without_http_and_recomputed_marker_is_required(self):
        self.smoke()
        with patch.object(r,'_owned_service',side_effect=AssertionError('no HTTP')):
            self.assertEqual(r.execute(self.path,'interface')['technical_valid_items'],6)
        marker=r._read(self.output/'smoke_complete.json');marker['normal_logical_completions']=0
        write(self.output/'smoke_complete.json',marker)
        with self.assertRaisesRegex(ValueError,'durable fixed-denominator'):
            r.verify_completion(self.output,'interface',self.ph,self.manifest)

    def test_local_durable_response_replay_does_not_resend(self):
        job=self.jobs('interface')[0];self.wire(job)
        self.assertFalse((self.output/'logical_results.jsonl').exists())
        first=r._settled_rows(self.output,'interface',self.ph,self.manifest)
        second=r._settled_rows(self.output,'interface',self.ph,self.manifest)
        self.assertEqual(first,second);self.assertEqual(len(first),1)
        self.assertEqual(len(r._rows(self.output/'requests.jsonl')),2)


class OwnershipTests(Fixture):
    def owned_record(self):
        now=time.time();item=dict(start_ticks=42,pgid=500,sid=500,command=['synthetic'])
        record=dict(state='running',kind='service',experiment='T041',gpu_id=1,session_id='synthetic-owned',
            plan_path=str(self.path),plan_sha256=self.ph,freeze_sha256=r.sha(r.runtime.freeze_path(self.path)),
            command=r.runtime.service_command(self.plan['config']),wrapper_pid=400,wrapper_identity=item,
            child_pid=500,child_identity=item)
        write(self.runtime_dir/'worker.json',record)
        event=dict(event='start',experiment='T041',kind='service',gpu_id=1,session_id='synthetic-owned',
            plan_sha256=self.ph,unix=now-100,wrapper_pid=400,wrapper_identity=item)
        (self.runtime_dir/'gpu_sessions.jsonl').write_bytes(r.encoded(event)+b'\n')
        return record

    def test_exact_owned_session_and_active_occupancy_bound_timeout(self):
        record=self.owned_record()
        with patch.object(r.runtime,'owned',return_value=True):
            timeout,sid=r._owned_service(self.path,self.plan,self.ph,record['freeze_sha256'])
        self.assertEqual(timeout,300);self.assertEqual(sid,'synthetic-owned')
        self.plan['config']['gpu_limit_seconds']=200
        with patch.object(r.runtime,'owned',return_value=True):
            timeout,_=r._owned_service(self.path,self.plan,self.ph,record['freeze_sha256'])
        self.assertGreater(timeout,35);self.assertLess(timeout,39)

    def test_foreign_plan_command_or_pid_is_never_adopted(self):
        original=self.owned_record()
        for key,value in (('plan_sha256','0'*64),('command',['foreign']),('freeze_sha256','0'*64)):
            write(self.runtime_dir/'worker.json',dict(original,**{key:value}))
            with self.subTest(key=key),patch.object(r.runtime,'owned',return_value=True),self.assertRaisesRegex(ValueError,'exact live owned'):
                r._owned_service(self.path,self.plan,self.ph,original['freeze_sha256'])
        write(self.runtime_dir/'worker.json',original)
        with patch.object(r.runtime,'owned',return_value=False),self.assertRaisesRegex(ValueError,'exact live owned'):
            r._owned_service(self.path,self.plan,self.ph,original['freeze_sha256'])


class RealProgramAdapterTests(unittest.TestCase):
    def test_shared_executor_preserves_binding_failure_as_nonretryable_and_ignores_final_answer(self):
        with tempfile.TemporaryDirectory()as temp:
            path=write(Path(temp)/'exposed.json',dict(sample_id='synthetic',pdf_sha256='a'*64,tokens={}))
            job=dict(sample_id='synthetic',pdf_sha256='a'*64,source_index_path=str(path),source_index_sha256=r.sha(path))
            output=dict(program=dict(op='return',args=[dict(literal='10')]),unit=None,answer_format='integer',
                        reason='Synthetic exact literal.',final_answer='999')
            b=r.normal_response(response(r.encoded(output).decode()),200,dict(job,arm='B',execution_arm='B'))
            c=r.normal_response(response(r.encoded(output).decode()),200,dict(job,arm='C',execution_arm='C'))
            self.assertEqual(b['predicted_answer'],'10');self.assertEqual(b['execution_status'],'success')
            self.assertEqual(c['execution_status'],'failed');self.assertEqual(c['reason'],'unbound_literal')
            self.assertTrue(c['technical_valid']);self.assertFalse(c['technical_retryable'])
            malformed=r.normal_response(response('{"program":'),200,dict(job,arm='C',execution_arm='C'))
            self.assertFalse(malformed['technical_valid']);self.assertFalse(malformed['technical_retryable'])


class NormalAResponseTests(unittest.TestCase):
    def test_normal_a_unique_terminal_and_no_query_update(self):
        self.assertTrue(r.normal_response(response(),200)['technical_valid'])
        for text,finish in (('', 'stop'),('<answer> </answer>','stop'),('<answer>1</answer><answer>2</answer>','stop'),
                            ('<query_update>x</query_update><answer>1</answer>','stop'),('<answer>1</answer>','length')):
            result=r.normal_response(response(text,finish),200)
            self.assertFalse(result['technical_valid']);self.assertFalse(result['technical_retryable'])


if __name__=='__main__':unittest.main()
