"""Synthetic CPU-only reader preparation, journaling and ownership checks."""
from copy import deepcopy
import base64
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from src.t039 import headroom_reader as reader


PNG = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl6UV8AAAAASUVORK5CYII=')


def write(path, value, *, rows=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(b''.join(reader.encoded(r)+b'\n' for r in value) if rows else reader.encoded(value)+b'\n')
    return str(path.resolve())


def response(text='<answer>synthetic value</answer>', *, finish='stop', model='docmemo-model'):
    return reader.encoded(dict(model=model,choices=[dict(finish_reason=finish,message=dict(content=text))],
        usage=dict(prompt_tokens=100,completion_tokens=10,total_tokens=110)))


class FakeMeasurements:
    def __init__(self,text=300,visual=256):self.text=text;self.visual=visual
    def visual_tokens(self,height,width):return self.visual
    def text_tokens(self,payload):return self.text


class Fixture:
    """50 fictional cases; ranking loader is explicitly mocked, no real PDF."""
    def __init__(self,root,opportunities=4):
        root.mkdir(parents=True,exist_ok=True)
        self.root=root; self.output=root/'reader'; self.cases=[]; self.ranks={}; self.mapping=[]
        png=root/'whole.png';png.write_bytes(PNG)
        self.index=root/'retrieval'/'retrieval_index.json'
        write(self.index,dict(synthetic=True))
        for i in range(50):
            case=dict(sample_id=f'fictional-{i:02}',doc_id=f'fictional-{i}.pdf',
                question=f'Find the fictional record value for archive {i}.',
                pdf_sha256=reader.digest(['synthetic pdf',i]),total_pages=10,
                selection_rank=f'{i:064x}',split='formal' if i<48 else 'interface',
                pdf_path=str(root/f'fictional-{i}.pdf'),native_index_path=str(root/f'native-{i}.json'),
                native_index_sha256=reader.digest(['synthetic native',i]))
            case['question_sha256']=reader.digest(case['question']);self.cases.append(case)
            ranking=dict(selected_ranked_pages=list(range(1,9)),source_measurements=[dict(page_1based=p,
                render=dict(path=str(png),sha256=reader.sha(png),width=1,height=1,dpi=150,
                    colorspace='RGB',alpha=False,complete_original_page=True)) for p in range(1,11)])
            self.ranks[case['sample_id']]=ranking
            write(self.index.parent/'cases'/(case['sample_id']+'.json'),ranking)
            if i<48:
                identity={k:case[k] for k in ('sample_id','pdf_sha256','question_sha256')}
                cp=root/'certificates'/(case['sample_id']+'.json')
                if i<opportunities or i==opportunities:
                    write(cp,dict(identity,status='SOURCE_CERTIFIED',support_pages=[9 if i<opportunities else 8],
                        reviewer_ids=['independent-a','independent-b']))
                    self.mapping.append(dict(identity,status='SOURCE_CERTIFIED',source_certificate_path=str(cp),
                        certification_level='complete_support_set',support_pages=[9 if i<opportunities else 8],
                        reviewer_ids=['independent-a','independent-b'],certification_receipt_sha256=reader.sha(cp)))
                else:
                    write(cp,dict(identity,status='UNRESOLVED_NEUTRAL_CONTROL',support_pages=None))
                    self.mapping.append(dict(identity,status='UNRESOLVED_NEUTRAL_CONTROL',reason='synthetic ambiguity',
                        source_certificate_path=str(cp),source_review_receipt_sha256=reader.sha(cp)))
        self.cases_path=root/'cases.jsonl';write(self.cases_path,self.cases,rows=True)
        self.mapping_path=root/'oracle_mapping.jsonl';write(self.mapping_path,self.mapping,rows=True)
        self.receipt_path=root/'oracle_mapping_receipt.json';self.update_receipt()

    def update_receipt(self):
        c=sum(r['status']=='SOURCE_CERTIFIED' for r in self.mapping)
        write(self.receipt_path,dict(experiment='T039_HEADROOM',
            kind='dual_source_positive_mapping_with_ROOT_original_replay',formal_cases=48,
            source_certified_cases=c,unresolved_neutral_cases=48-c,
            mapping_path=str(self.mapping_path),mapping_sha256=reader.sha(self.mapping_path),
            input_sha256={'DO_NOT_OPEN_NATIVE_GT_OR_SOURCE_PACKET':reader.digest('private')}))

    def args(self):
        return dict(cases_path=str(self.cases_path),cases_sha256=reader.sha(self.cases_path),
            oracle_receipt_path=str(self.receipt_path),oracle_receipt_sha256=reader.sha(self.receipt_path),
            retrieval_index_path=str(self.index),retrieval_index_sha256=reader.sha(self.index),
            retrieval_plan_sha256=reader.digest('frozen synthetic encoder plan'))

    def load_ranking(self,case,*args):return deepcopy(self.ranks[case['sample_id']])

    def prepare(self,measurements=None):
        with patch.object(reader.retrieval,'load_ranking_result',side_effect=self.load_ranking):
            return reader.prepare_requests(**self.args(),output_dir=self.output,
                measurements=measurements or FakeMeasurements())


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.fixture=Fixture(self.root)

    def test_fixed48_c_p_neutral_and_supported_samepage_are_distinct(self):
        m=self.fixture.prepare();report=reader._read(self.fixture.output/'opportunity.json')
        self.assertEqual((report['formal_cases'],report['source_certified_cases'],report['source_swap_opportunities']),(48,5,4))
        self.assertEqual(report['unresolved_neutral_cases'],43)
        self.assertEqual((m['formal_logical_requests'],m['interface_logical_requests']),(144,4))
        self.assertEqual(m['physical_request_count'],104)  # 100 B/R plus4 changed O
        jobs={j['job_id']:j for j in m['logical_requests']}
        self.assertEqual(jobs['fictional-00:O']['pages_for_qa'],[1,2,3,4,5,6,7,9])
        self.assertEqual(jobs['fictional-00:B']['pages_for_qa'],list(range(1,9)))
        self.assertNotEqual(jobs['fictional-00:B']['request_sha256'],jobs['fictional-00:R']['request_sha256'])
        for sample in ('fictional-04','fictional-05'):
            self.assertEqual(jobs[sample+':R']['request_sha256'],jobs[sample+':O']['request_sha256'])
        self.assertNotIn('fictional-48:O',jobs)
        self.assertFalse(any('answer' in j['input'] or 'oracle' in j['input'] for j in jobs.values()))
        payload=json.loads(Path(jobs['fictional-00:O']['payload_path']).read_bytes())
        self.assertIn('navigation_overview\":\"\"',payload['messages'][0]['content'][0]['text'])
        self.assertTrue(payload['messages'][0]['content'][0]['text'].startswith(reader.prep.FINAL_INSTRUCTION))
        self.assertEqual(reader.sha(jobs['fictional-00:O']['payload_path']),jobs['fictional-00:O']['request_sha256'])

    def test_p_below4_keeps_complete_report_and_builds_no_qa_manifest_or_local_processor(self):
        fixture=Fixture(self.root/'stop',opportunities=3)
        with patch.object(reader,'LocalReaderMeasurements',side_effect=AssertionError('must not load processor')):
            result=fixture.prepare()
        self.assertEqual(result['status'],'SOURCE_SWAP_OPPORTUNITY_INSUFFICIENT')
        self.assertIsNone(result['prepared_manifest_path'])
        self.assertFalse((fixture.output/'prepared_manifest.json').exists())
        report=reader._read(fixture.output/'opportunity.json')
        self.assertEqual(len(report['cases']),48)
        self.assertEqual((report['source_certified_cases'],report['source_swap_opportunities']),(4,3))

    def test_budget_failure_does_not_drop_images_or_replace_question(self):
        with self.assertRaisesRegex(ValueError,'exceeds'):
            self.fixture.prepare(FakeMeasurements(text=20001))
        self.assertFalse((self.fixture.output/'prepared_manifest.json').exists())
        report=reader._read(self.fixture.output/'opportunity.json')
        self.assertEqual(report['formal_cases'],48)

    def test_bad_question_sha_labels_or_mapping_join_fail_before_generation(self):
        original=deepcopy(self.fixture.cases)
        for kind in ('qsha','answer','pdfjoin'):
            self.fixture.cases=deepcopy(original)
            if kind=='qsha':self.fixture.cases[0]['question']='changed'
            elif kind=='answer':self.fixture.cases[0]['answer']=0
            else:self.fixture.mapping[0]['pdf_sha256']=reader.digest('different pdf')
            write(self.fixture.cases_path,self.fixture.cases,rows=True)
            write(self.fixture.mapping_path,self.fixture.mapping,rows=True);self.fixture.update_receipt()
            with self.subTest(kind=kind),self.assertRaises(ValueError):self.fixture.prepare()

    def test_payload_seed_image_bytes_and_prompt_are_all_bound(self):
        manifest=self.fixture.prepare();job=manifest['logical_requests'][0]
        path=Path(job['payload_path']);original=path.read_bytes()
        for field in ('seed','instruction','image'):
            payload=json.loads(original)
            if field=='seed':payload['seed']=39102
            elif field=='instruction':payload['messages'][0]['content'][0]['text']+='extra clue'
            else:payload['messages'][0]['content'][2]['image_url']['url']+='AAAA'
            path.write_bytes(reader.encoded(payload))
            with self.subTest(field=field),self.assertRaises(ValueError):reader._payload(job)
            path.write_bytes(original)

    def test_incomplete_or_equal_seed_manifest_cannot_hide_denominator(self):
        original=self.fixture.prepare()
        for kind in ('drop','seed','Rpages','neutralias'):
            m=deepcopy(original)
            if kind=='drop':m['logical_requests'].pop()
            elif kind=='seed':m['logical_requests'][1]['seed']=39101
            elif kind=='Rpages':m['logical_requests'][1]['pages_for_qa']=[2,3,4,5,6,7,8,9]
            else:m['logical_requests'][17]['request_sha256']=reader.digest('different')
            with self.subTest(kind=kind),self.assertRaises(ValueError):reader.validate_manifest(m,verify_payloads=False)

    def test_actual_local_processor_and_chat_template_contract_cpu_only(self):
        processor=type('Processor',(),dict(merge_size=2,get_number_of_image_patches=lambda self,h,w:1024))()
        calls=[]
        class Tokenizer:
            def apply_chat_template(self,messages,**kwargs):
                calls.append(kwargs);return {'input_ids':[1,2,3]}
        with patch('transformers.AutoImageProcessor.from_pretrained',return_value=processor) as im, \
             patch('transformers.AutoTokenizer.from_pretrained',return_value=Tokenizer()) as tok:
            measure=reader.LocalReaderMeasurements()
        self.assertEqual(measure.visual_tokens(1000,800),256)
        self.assertEqual(measure.text_tokens(dict(messages=[],chat_template_kwargs={'enable_thinking':False})),3)
        self.assertEqual(calls,[dict(tokenize=True,add_generation_prompt=True,enable_thinking=False)])
        self.assertTrue(im.call_args.kwargs['local_files_only'])
        self.assertTrue(tok.call_args.kwargs['local_files_only'])

    def test_external_plan_binds_small_sources_and_payloads_without_rehashing_weights(self):
        manifest=self.fixture.prepare();mp=self.fixture.output/'prepared_manifest.json'
        protocol=self.root/'protocol.md';protocol.write_text('Synthetic fixed protocol')
        gate=self.root/'gate.json';write(gate,dict(passed=True))
        plan=dict(config=dict(artifact_dir=str(self.root)),reader=dict(output_dir=str(self.fixture.output),
            prepared_manifest_path=str(mp),prepared_manifest_sha256=reader.sha(mp)),
            protocol=dict(path=str(protocol),sha256=reader.sha(protocol)),
            data_gate=dict(path=str(gate),sha256=reader.sha(gate)),
            source_mapping_receipt=dict(path=str(self.fixture.receipt_path),sha256=reader.sha(self.fixture.receipt_path)))
        pp=self.root/'reader_plan.json';write(pp,plan);ph=reader.sha(pp)
        sources=dict(manifest['source_sha256']);sources[str(Path(reader.runtime.__file__).resolve())]=reader.sha(reader.runtime.__file__)
        resources={str(mp):reader.sha(mp),str(protocol):reader.sha(protocol),str(gate):reader.sha(gate),
            str(self.fixture.receipt_path):reader.sha(self.fixture.receipt_path),
            '/not/read/again/large-model.safetensors':reader.digest('already verified by owned parent')}
        frozen=dict(schema_version=1,experiment='T039_HEADROOM',plan_sha256=ph,sources=sources,resources=resources)
        write(reader.runtime.freeze_path(pp),frozen)
        with patch.object(reader.runtime,'_basic_plan',return_value=(plan,ph)):
            loaded,actual,prepared=reader.load_plan(pp)
            self.assertEqual((loaded,actual,prepared),(plan,ph,manifest))
            frozen['sources'][str(Path(reader.__file__).resolve())]=reader.digest('changed reader')
            write(reader.runtime.freeze_path(pp),frozen)
            with self.assertRaisesRegex(ValueError,'source changed'):reader.load_plan(pp)


class NormalResponseTests(unittest.TestCase):
    def test_normal_refusal_and_value_do_not_judge_correctness(self):
        for text,kind in [('<answer>0</answer>','answer'),('<not_answerable>Insufficient support</not_answerable>','not_answerable')]:
            parsed=reader.normal_response(response(text),200)
            self.assertEqual(parsed['execution_status'],'success')
            self.assertEqual(parsed['answer_type'],kind)
            self.assertEqual(parsed['usage']['total_tokens'],110)

    def test_nonunique_unclosed_nested_blank_wrong_model_or_length_is_known_failure(self):
        bad=[b'not json',response('<answer></answer>'),response('<answer>x</answer><answer>y</answer>'),
             response('<answer>x'),response('<answer><not_answerable>x</not_answerable></answer>'),
             response('<answer>0</answer><query_update>read more</query_update>'),
             response('<query_update>read more</query_update>'),
             response('<ANSWER>x</ANSWER>'),response(finish='length'),response(model='other'),
             reader.encoded(dict(model='docmemo-model',choices=[dict(finish_reason='stop',message=None)]))]
        for body in bad:
            with self.subTest(body=body):self.assertEqual(reader.normal_response(body,200)['execution_status'],'failed')
        self.assertEqual(reader.normal_response(response(),500)['execution_status'],'failed')
        raw=json.loads(response());raw['usage']['total_tokens']=1
        self.assertIsNone(reader.normal_response(reader.encoded(raw),200)['usage'])


class FakeResponse:
    def __init__(self,body=None,status=200):self.content=body or response();self.status_code=status


class FakeClient:
    def __init__(self,output,responses=None,error=None):self.output=output;self.responses=list(responses or []);self.error=error;self.calls=[]
    def post(self,url,**kwargs):
        events=reader._rows(self.output/'requests.jsonl')
        assert events[-1]['event']=='start'  # durable reservation already exists
        self.calls.append((url,kwargs))
        if self.error:raise self.error
        return self.responses.pop(0) if self.responses else FakeResponse()


class JournalTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.fixture=Fixture(self.root)
        self.manifest=self.fixture.prepare();self.output=self.fixture.output;self.ph=reader.digest('synthetic reader plan')
        self.jobs=self.manifest['logical_requests'];self.interface=[j for j in self.jobs if j['split']=='interface']

    def wire(self,job,client=None,attempt=1):
        return reader._wire(self.output,job,job['split'],attempt,self.ph,self.manifest,
            client or FakeClient(self.output),'http://127.0.0.1:8039/v1',300.,'owned-session')

    def smoke(self):
        for job in self.interface:self.wire(job)
        reader._settled_rows(self.output,'interface',self.ph,self.manifest)
        marker=reader._stage_projection(self.output,'interface',self.ph,self.manifest)
        reader._save_once(self.output/'smoke_complete.json',marker)
        return marker

    def judge_receipt(self):
        write(self.root/'grading'/'smoke_complete.json',dict(passed=True,reader_plan_sha256=self.ph,
            prepared_manifest_sha256=reader._manifest_hash(self.manifest),
            smoke_completion_sha256=reader.sha(self.output/'smoke_complete.json'),logical_items=4,
            valid_judge_outputs=4,evaluator_sha256=reader.EVALUATOR_SHA256,model='gpt-6-luna',
            note='validity only; no accuracy threshold'))

    def test_raw_is_durable_and_journal_start_precedes_request(self):
        end=self.wire(self.interface[0]);starts,ends=reader.checked_journal(self.output,self.ph,self.manifest)
        self.assertEqual(len(starts),1);self.assertEqual(len(ends),1)
        self.assertEqual(Path(end['response_path']).read_bytes(),response())
        self.assertEqual(end['usage']['total_tokens'],110)
        rows=reader._settled_rows(self.output,'interface',self.ph,self.manifest)
        self.assertEqual(rows[self.interface[0]['job_id']]['execution_status'],'success')

    def test_unknown_transport_and_unmatched_start_block_resume_without_retry(self):
        with self.assertRaisesRegex(RuntimeError,'Unknown HTTP'):
            self.wire(self.interface[0],FakeClient(self.output,error=TimeoutError('synthetic timeout')))
        with self.assertRaisesRegex(ValueError,'Unknown HTTP'):reader.checked_journal(self.output,self.ph,self.manifest)
        events=reader._rows(self.output/'requests.jsonl');write(self.output/'requests.jsonl',events[:1],rows=True)
        with self.assertRaisesRegex(ValueError,'Unsettled'):reader.collect_results(self.output,self.ph,self.manifest)

    def test_total_wall_clock_deadline_is_unknown_and_cannot_be_retried(self):
        class SlowSyntheticClient(FakeClient):
            def post(self,url,**kwargs):
                time.sleep(.2)
                return FakeResponse()
        with self.assertRaisesRegex(RuntimeError,'Unknown HTTP'):
            reader._wire(self.output,self.interface[0],'interface',1,self.ph,self.manifest,
                SlowSyntheticClient(self.output),'http://127.0.0.1:8039/v1',.01,'owned-session')
        with self.assertRaisesRegex(ValueError,'Unknown HTTP'):reader.checked_journal(self.output,self.ph,self.manifest)
        self.assertEqual(len(reader._rows(self.output/'requests.jsonl')),2)

    def test_stop_before_reservation_does_not_consume_or_send_request(self):
        abort=threading.Event();abort.set();client=FakeClient(self.output)
        with self.assertRaisesRegex(RuntimeError,'before reservation'):
            reader._wire(self.output,self.interface[0],'interface',1,self.ph,self.manifest,
                client,'http://127.0.0.1:8039/v1',300.,'owned-session',abort=abort)
        self.assertFalse(client.calls)
        self.assertEqual(reader._rows(self.output/'requests.jsonl'),[])

    def test_smoke_known_failure_can_retry_but_good_output_cannot_and_cap6_is_global(self):
        self.wire(self.interface[0],FakeClient(self.output,[FakeResponse(response(finish='length'))]))
        self.assertEqual(reader._settled_rows(self.output,'interface',self.ph,self.manifest),{})
        self.wire(self.interface[0],attempt=2)
        reader.checked_journal(self.output,self.ph,self.manifest)
        self.wire(self.interface[0],attempt=3)
        with self.assertRaisesRegex(ValueError,'settled failed'):reader.checked_journal(self.output,self.ph,self.manifest)

    def test_smoke_stage_projection_remains_valid_after_formal_append_and_alias_is_exact(self):
        smoke=self.smoke();self.judge_receipt();reader.formal_preconditions(self.output,self.ph,self.manifest)
        neutral=[j for j in self.jobs if j['job_id']=='fictional-05:R'][0]
        self.wire(neutral);rows=reader._settled_rows(self.output,'formal',self.ph,self.manifest)
        r=rows['fictional-05:R'];o=rows['fictional-05:O']
        self.assertEqual(r['response_sha256'],o['response_sha256'])
        self.assertEqual(r['request_id'],o['request_id']);self.assertFalse(o['physical_request'])
        self.assertEqual(o['source_job_id'],'fictional-05:R')
        self.assertEqual(reader.verify_completion(self.output,'interface',self.ph,self.manifest),smoke)

    def test_formal_requires_all4_valid_formats_and_standing_judge_receipt(self):
        with self.assertRaises(FileNotFoundError):reader.formal_preconditions(self.output,self.ph,self.manifest)
        self.smoke()
        with self.assertRaises(FileNotFoundError):reader.formal_preconditions(self.output,self.ph,self.manifest)
        self.judge_receipt();path=self.root/'grading'/'smoke_complete.json';value=reader._read(path)
        value['valid_judge_outputs']=3;write(path,value)
        with self.assertRaisesRegex(ValueError,'standing-judge'):reader.formal_preconditions(self.output,self.ph,self.manifest)
        self.judge_receipt();reader.formal_preconditions(self.output,self.ph,self.manifest)
        self.wire(self.jobs[0]);reader.checked_journal(self.output,self.ph,self.manifest)
        value=reader._read(path);value['extra']='changed after launch';write(path,value)
        with self.assertRaisesRegex(ValueError,'preconditions'):reader.checked_journal(self.output,self.ph,self.manifest)

    def test_failed_formal_stays_in_denominator_and_cannot_be_retried(self):
        self.smoke();self.judge_receipt();reader.formal_preconditions(self.output,self.ph,self.manifest)
        self.wire(self.jobs[0],FakeClient(self.output,[FakeResponse(response(finish='length'))]))
        rows=reader._settled_rows(self.output,'formal',self.ph,self.manifest)
        self.assertEqual(rows[self.jobs[0]['job_id']]['execution_status'],'failed')
        self.assertEqual(rows[self.jobs[0]['job_id']]['predicted_answer'],'')
        self.wire(self.jobs[0],attempt=2)
        with self.assertRaisesRegex(ValueError,'settled failed'):reader.checked_journal(self.output,self.ph,self.manifest)

    def test_tampered_raw_usage_or_logical_alias_fails_closed(self):
        end=self.wire(self.interface[0]);reader._settled_rows(self.output,'interface',self.ph,self.manifest)
        resultpath=self.output/'logical_results.jsonl';original=resultpath.read_bytes()
        row=json.loads(original);row['predicted_answer']='forged answer';write(resultpath,[row],rows=True)
        with self.assertRaisesRegex(ValueError,'differs'):reader.collect_results(self.output,self.ph,self.manifest)
        resultpath.write_bytes(original)
        rawpath=Path(end['response_path']);rawpath.write_bytes(response('<answer>altered</answer>'))
        with self.assertRaisesRegex(ValueError,'raw response'):reader.checked_journal(self.output,self.ph,self.manifest)

    def test_completion_requires_every_formal_logical_item_and_preserves_failures(self):
        self.smoke();self.judge_receipt();reader.formal_preconditions(self.output,self.ph,self.manifest)
        for physical in self.manifest['physical_requests']:
            if physical['split']!='formal':continue
            job=next(j for j in self.jobs if j['job_id']==physical['logical_job_ids'][0])
            self.wire(job,FakeClient(self.output,[FakeResponse(response(finish='length') if job==self.jobs[0] else response())]))
        rows=reader._settled_rows(self.output,'formal',self.ph,self.manifest)
        marker=reader._stage_projection(self.output,'formal',self.ph,self.manifest)
        self.assertEqual(marker['expected_logical_requests'],144)
        self.assertEqual(marker['failed_logical_completions'],1)
        self.assertEqual(marker['physical_requests'],100)
        reader._save_once(self.output/'formal_complete.json',marker)
        self.assertEqual(reader.verify_completion(self.output,'formal',self.ph,self.manifest),marker)
        # A crash after formal marker persistence but before the cleanup marker
        # must be recoverable without another request or a live service.
        pp=self.root/'reader_plan.json';write(pp,dict(synthetic=True));write(reader.runtime.freeze_path(pp),dict(synthetic=True))
        plan=dict(reader=dict(output_dir=str(self.output)),config=dict(runtime_dir=str(self.root/'runtime'),completion_marker='generation_complete.json'))
        with patch.object(reader,'load_plan',return_value=(plan,self.ph,self.manifest)), \
             patch.object(reader,'_owned_service',side_effect=AssertionError('no HTTP/service adoption')):
            self.assertEqual(reader.execute(pp,'formal'),marker)
        self.assertEqual(reader._read(self.root/'runtime'/'generation_complete.json')['plan_sha256'],self.ph)
        resultpath=self.output/'logical_results.jsonl';results=reader._rows(resultpath)
        write(resultpath,results[:-1],rows=True)
        with self.assertRaisesRegex(ValueError,'missing fixed'):reader.verify_completion(self.output,'formal',self.ph,self.manifest)

    def test_executor_smoke_known_settled_retries_are_exact_and_global_cap_is6(self):
        pp=self.root/'reader_plan.json';write(pp,dict(synthetic=True));write(reader.runtime.freeze_path(pp),dict(synthetic=True))
        plan=dict(reader=dict(output_dir=str(self.output)),config=dict(endpoint='http://127.0.0.1:8039/v1'))
        failed=FakeResponse(response(finish='length'))
        client=FakeClient(self.output,[failed,failed]+[FakeResponse() for _ in range(4)])
        client.__class__.__enter__=lambda self:self
        client.__class__.__exit__=lambda *_:None
        with patch.object(reader,'load_plan',return_value=(plan,self.ph,self.manifest)), \
             patch.object(reader,'_owned_service',return_value=(300.,'owned-session')), \
             patch('httpx.Client',return_value=client) as constructor:
            marker=reader.execute(pp,'interface')
        self.assertEqual((marker['physical_requests'],marker['normal_logical_completions']),(6,4))
        self.assertEqual(len(client.calls),6)
        self.assertEqual(client.calls[0][1]['content'],client.calls[1][1]['content'])
        self.assertEqual(client.calls[1][1]['content'],client.calls[2][1]['content'])
        self.assertFalse(constructor.call_args.kwargs['trust_env'])
        self.assertFalse(constructor.call_args.kwargs['follow_redirects'])
        # Completing smoke does not write the runtime's formal cleanup marker.
        self.assertFalse((self.root/'generation_complete.json').exists())

    def test_executor_unknown_blocks_second_invocation_without_any_new_post(self):
        pp=self.root/'reader_plan.json';write(pp,dict(synthetic=True));write(reader.runtime.freeze_path(pp),dict(synthetic=True))
        plan=dict(reader=dict(output_dir=str(self.output)),config=dict(endpoint='http://127.0.0.1:8039/v1'))
        client=FakeClient(self.output,error=TimeoutError('synthetic unknown'))
        client.__class__.__enter__=lambda self:self
        client.__class__.__exit__=lambda *_:None
        with patch.object(reader,'load_plan',return_value=(plan,self.ph,self.manifest)), \
             patch.object(reader,'_owned_service',return_value=(300.,'owned-session')), \
             patch('httpx.Client',return_value=client):
            with self.assertRaisesRegex(RuntimeError,'Unknown HTTP'):reader.execute(pp,'interface')
            with self.assertRaisesRegex(ValueError,'Unknown HTTP'):reader.execute(pp,'interface')
        self.assertEqual(len(client.calls),1)

    def test_third_smoke_retry_is_blocked_even_below_six_total_calls(self):
        pp=self.root/'reader_plan.json';write(pp,dict(synthetic=True));write(reader.runtime.freeze_path(pp),dict(synthetic=True))
        plan=dict(reader=dict(output_dir=str(self.output)),config=dict(endpoint='http://127.0.0.1:8039/v1'))
        failed=FakeResponse(response(finish='length'));client=FakeClient(self.output,[failed]*6)
        client.__class__.__enter__=lambda self:self
        client.__class__.__exit__=lambda *_:None
        with patch.object(reader,'load_plan',return_value=(plan,self.ph,self.manifest)), \
             patch.object(reader,'_owned_service',return_value=(300.,'owned-session')), \
             patch('httpx.Client',return_value=client):
            with self.assertRaisesRegex(ValueError,'two total'):reader.execute(pp,'interface')
        self.assertEqual(len(client.calls),3)
        reader.checked_journal(self.output,self.ph,self.manifest)
        # Replay validation also refuses a manually injected third retry.
        self.wire(self.interface[0],FakeClient(self.output,[failed]),attempt=4)
        with self.assertRaisesRegex(ValueError,'global split cap'):reader.checked_journal(self.output,self.ph,self.manifest)


class OwnershipTests(unittest.TestCase):
    def test_remaining_timeout_charges_settled_plus_active_and_preserves_release_reserve(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'reader_plan.json';write(path,{'synthetic':True})
            write(reader.runtime.freeze_path(path),{'synthetic':'freeze'})
            ph=reader.sha(path);fh=reader.sha(reader.runtime.freeze_path(path));now=1000.
            cfg=dict(reader.runtime.FIXED,runtime_dir=str(root),started_unix=1.,deadline_unix=2000.)
            worker=dict(state='running',kind='service',plan_path=str(path),plan_sha256=ph,freeze_sha256=fh,
                command=reader.runtime.service_command(cfg),child_pid=123,child_identity={'x':'child'},
                wrapper_pid=124,wrapper_identity={'x':'wrapper'},session_id='owned')
            write(root/'worker.json',worker)
            active=dict(session_id='owned',plan_sha256=ph,kind='service',unix=900.,wrapper_pid=124,wrapper_identity={'x':'wrapper'})
            totals=dict(occupied_seconds=14000.,unresolved_sessions=[active])
            with patch.object(reader.runtime,'owned',return_value=True),patch.object(reader.runtime,'session_totals',return_value=totals),patch.object(reader.time,'time',return_value=now):
                timeout,sid=reader._owned_service(path,dict(config=cfg),ph,fh)
                self.assertEqual((timeout,sid),(238.,'owned')) # 14400-14000-100-60-2
                totals['occupied_seconds']=14300.
                with self.assertRaisesRegex(RuntimeError,'safe launch'):reader._owned_service(path,dict(config=cfg),ph,fh)
            worker['plan_sha256']=reader.digest('foreign');write(root/'worker.json',worker)
            with self.assertRaisesRegex(ValueError,'exact live owned'):reader._owned_service(path,dict(config=cfg),ph,fh)


if __name__=='__main__':unittest.main()
