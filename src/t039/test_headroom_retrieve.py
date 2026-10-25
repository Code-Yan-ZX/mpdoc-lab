"""Synthetic full PDFs and fake scorers only; never load an encoder or CUDA."""
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from src.t039 import headroom_retrieve as retr
from src.t039 import headroom_runtime as runtime


def write(path, value, rows=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b''.join(retr.encoded(row) + b'\n' for row in value) if rows else retr.encoded(value) + b'\n')
    return str(path.resolve())


def base_case(root, number=0):
    question = f'Find PRIVATE_FINAL_NATIVE_CLUE_{number} for the fictional archive.'
    pdf = root / f'fictional-{number}.pdf'
    native = root / f'native-{number}.json'
    return dict(sample_id=f'synthetic-{number}', doc_id=pdf.name, pdf_path=str(pdf),
        pdf_sha256=retr.digest(['pdf', number]), total_pages=1,
        question=question, question_sha256=retr.digest(question), selection_rank=f'{number:064x}',
        split='formal' if number < 48 else 'interface',
        native_index_path=str(native), native_index_sha256=retr.digest(['native', number]))


class PureRankingTests(unittest.TestCase):
    def test_rrf_full_rank_ties_are_physical_page_ascending_and_top8(self):
        bm = {p: 0. for p in range(1, 14)}
        result = retr.fuse_scores(bm, bm, 13)
        self.assertEqual(result['rrf_ranked_pages'], list(range(1, 14)))
        self.assertEqual(result['selected_ranked_pages'], list(range(1, 9)))
        self.assertEqual(len(result['pages']), 13)
        crossed = retr.fuse_scores({1: 2., 2: 1.}, {1: 1., 2: 2.}, 2)
        self.assertEqual(crossed['pages'][0]['rrf_score'], crossed['pages'][1]['rrf_score'])
        self.assertEqual(crossed['rrf_ranked_pages'], [1, 2])

    def test_missing_duplicate_typed_or_nonfinite_page_scores_are_not_zero_filled(self):
        for scores, total in [({1: 1.}, 2), ({'1': 1.}, 1), ({1: True}, 1),
                              ({1: float('nan')}, 1), ({1: float('inf')}, 1), ({1: 0.}, False)]:
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                retr.fuse_scores(scores, scores, total)

    def test_full_native_text_last_clue_matters_unknown_text_is_explicit_zero(self):
        pages = [dict(page_1based=1, text='generic prefix ' * 2000 + 'RARENEEDLE', native_text_status='available'),
                 dict(page_1based=2, text='RARENEEDLE', native_text_status='unknown_no_valid_native_text'),
                 dict(page_1based=3, text='unrelated', native_text_status='available')]
        scores = retr.full_bm25_scores(pages, 'RARENEEDLE')
        self.assertGreater(scores[1], 0)
        self.assertEqual(scores[2], 0)
        self.assertEqual(scores[3], 0)

    def test_question_only_inputs_reject_zero_answers_or_nested_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            item = base_case(Path(directory))
            for key, value in [('answer', 0), ('evidence_pages_1based', []),
                    ('support_pages', [1]), ('score', 1), ('eligibility', {'nested': {'prediction': 'x'}})]:
                bad = dict(item, **{key: value})
                with self.subTest(key=key), self.assertRaises(ValueError):
                    retr.validate_case(bad)

    def test_native_index_never_accepts_mined_cases_or_missing_physical_pages(self):
        with tempfile.TemporaryDirectory() as directory:
            item = base_case(Path(directory)); item['total_pages'] = 2
            index = dict(pdf_path=item['pdf_path'],pdf_sha256=item['pdf_sha256'],
                pages=[dict(page_1based=i,text='',native_text_status='unknown_no_valid_native_text') for i in (1,2)])
            retr.validate_native_index(item,index)
            for edit in ('missing', 'duplicate', 'answer'):
                bad=deepcopy(index)
                if edit=='missing':bad['pages'].pop()
                elif edit=='duplicate':bad['pages'][1]['page_1based']=1
                else:bad['native_answer']=0
                with self.subTest(edit=edit),self.assertRaises(ValueError):
                    retr.validate_native_index(item,bad)


class FakeBackend:
    def __init__(self, fail_after=None):
        self.fail_after=fail_after;self.questions=[];self.image_sizes=[]
    def query(self,question):
        self.questions.append(question);return object()
    def score(self,query,image):
        if self.fail_after is not None and len(self.image_sizes)>=self.fail_after:
            raise RuntimeError('Synthetic interruption, no encoder involved')
        self.image_sizes.append(image.size)
        return 1.


@unittest.skipUnless(importlib.util.find_spec('pymupdf'), 'Use mpdoc CPU environment for generated-PDF tests')
class CacheTests(unittest.TestCase):
    def setUp(self):
        import pymupdf
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.case=base_case(self.root)
        self.case['total_pages']=10
        with pymupdf.open() as pdf:
            for i in range(10):
                page=pdf.new_page(width=120,height=100)
                page.insert_text((5,20),'generic archive',fontsize=7)
                if i==9:page.insert_text((5,35),'PRIVATE_FINAL_NATIVE_CLUE_0',fontsize=5)
            pdf.save(self.case['pdf_path'])
        self.case['pdf_sha256']=retr.sha(self.case['pdf_path'])
        self.native=retr.mine.extract_pdf(self.case['pdf_path'],self.case['pdf_sha256'])
        write(self.case['native_index_path'],self.native)
        self.case['native_index_sha256']=retr.sha(self.case['native_index_path'])
        self.identity=retr.case_identity(self.case,retr.digest('plan'),retr.digest('model resources'))
        self.out=self.root/'retrieval';self.guards=0
    def guard(self):self.guards+=1
    def run_case(self,backend):
        return retr.process_case(self.case,self.native,self.identity,self.out,lambda:backend,self.guard)

    def test_every_full_page_scored_and_rendered_at150dpi_before_top8(self):
        backend=FakeBackend();path,result,counts=self.run_case(backend)
        self.assertEqual(backend.questions,[self.case['question']])
        self.assertEqual(len(backend.image_sizes),10)
        self.assertEqual(counts['page_encoder_forwards'],10)
        self.assertEqual(result['bm25_ranked_pages'][0],10)
        self.assertEqual([r['page_1based'] for r in result['source_measurements']],list(range(1,11)))
        self.assertEqual(len(result['selected_ranked_pages']),8)
        self.assertEqual({r['render']['dpi'] for r in result['source_measurements']},{150})
        self.assertEqual({r['render']['colorspace'] for r in result['source_measurements']},{'RGB'})
        self.assertEqual(backend.image_sizes,[(250,209)]*10)
        self.assertNotIn('PRIVATE_FINAL_NATIVE_CLUE_0',path.read_text())

    def test_partial_resume_preserves_cached_prefix_and_never_skips_a_page(self):
        first=FakeBackend(fail_after=2)
        with self.assertRaisesRegex(RuntimeError,'Synthetic interruption'):self.run_case(first)
        journal=self.out/'cases'/f"{self.case['sample_id']}.pages.jsonl"
        cached=retr.load_progress(journal,self.identity,self.native['pages'],
            retr.full_bm25_scores(self.native['pages'],self.case['question']),self.out)
        self.assertEqual([r['page_1based'] for r in cached],[1,2])
        second=FakeBackend();_,result,counts=self.run_case(second)
        self.assertEqual(len(second.image_sizes),8)
        self.assertEqual(counts,dict(page_encoder_forwards=8,query_encoder_forwards=1,cached_pages=2))
        self.assertEqual(result['source_measurements'][:2],cached)
        self.assertEqual(len(result['pages']),10)
        with patch.object(retr,'ColQwenBackend',side_effect=AssertionError('actual model')):
            _,again,counts=self.run_case(None)
        self.assertEqual(again,result)
        self.assertEqual(counts['page_encoder_forwards'],0)

    def test_changed_question_identity_rejects_cache_without_forward(self):
        self.run_case(FakeBackend())
        self.case['question']='A different full question'
        self.case['question_sha256']=retr.digest(self.case['question'])
        self.identity=retr.case_identity(self.case,retr.digest('plan'),retr.digest('model resources'))
        with self.assertRaisesRegex(ValueError,'identity differs'):
            self.run_case(None)

    def test_invalid_cached_scores_skipped_pages_and_truncated_journal_fail_closed(self):
        self.run_case(FakeBackend())
        journal=self.out/'cases'/f"{self.case['sample_id']}.pages.jsonl"
        original=journal.read_bytes()
        for edit in ('boolscore','skip','truncated','source'):
            records=[json.loads(s) for s in original.splitlines()]
            if edit=='boolscore':
                records[1]['colqwen_score']=True
                records[1]=retr._seal({k:v for k,v in records[1].items() if k!='record_sha256'})
            elif edit=='skip':records.pop(1)
            elif edit=='source':
                records[1]['native_text_characters']+=1
                records[1]=retr._seal({k:v for k,v in records[1].items() if k!='record_sha256'})
            if edit=='truncated':journal.write_bytes(original[:-1])
            else:write(journal,records,True)
            with self.subTest(edit=edit),self.assertRaises(ValueError):self.run_case(None)
        journal.write_bytes(original)

    def test_tampered_completed_rankings_or_png_never_reused(self):
        path,result,_=self.run_case(FakeBackend());original=path.read_bytes()
        altered=deepcopy(result);altered['selected_ranked_pages']=list(reversed(altered['selected_ranked_pages']))
        write(path,altered)
        with self.assertRaisesRegex(ValueError,'ranking/selection'):self.run_case(None)
        path.write_bytes(original)
        png=Path(result['source_measurements'][0]['render']['path']);png.write_bytes(png.read_bytes()+b'changed')
        with self.assertRaisesRegex(ValueError,'PNG bytes'):self.run_case(None)

    def test_cpu_consumer_verifies_frozen_index_source_and_full_cached_result(self):
        path,result,_=self.run_case(FakeBackend())
        entries=[dict(sample_id=self.case['sample_id'],split='formal',pdf_sha256=self.case['pdf_sha256'],
            question_sha256=self.case['question_sha256'],total_pages=10,path=str(path),sha256=retr.sha(path))]
        entries.extend(dict(sample_id=f'other-{i}',split='formal' if i<48 else 'interface',
            pdf_sha256=retr.digest(['other-pdf',i]),question_sha256=retr.digest(['q',i]),total_pages=1,
            path=str(self.out/'cases'/f'other-{i}.json'),sha256=retr.digest(['result',i])) for i in range(1,50))
        index=write(self.out/'retrieval_index.json',dict(status='FULLSOURCE_RANKINGS_COMPLETE',
            plan_sha256=self.identity['plan_sha256'],rules_sha256=retr.RULES_SHA256,
            model_resources_sha256=self.identity['model_resources_sha256'],cases=entries,
            case_count=50,formal_cases=48,interface_cases=2,physical_pages=59))
        checked=retr.load_ranking_result(self.case,index,retr.sha(index),self.identity['plan_sha256'])
        self.assertEqual(checked,result)
        with self.assertRaisesRegex(ValueError,'index SHA'):
            retr.load_ranking_result(self.case,index,retr.digest('foreign'),self.identity['plan_sha256'])
        with self.assertRaisesRegex(ValueError,'ranking identity'):
            retr.load_ranking_result(self.case,index,retr.sha(index),retr.digest('foreign-plan'))


class OwnershipTests(unittest.TestCase):
    def test_direct_cli_and_wrong_worker_kind_block_before_model_import(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'plan.json';worker=root/'worker.json'
            plan=dict(config=dict(runtime_dir=str(root),python_path='/synthetic/python'),
                encoder=dict(argv=['/synthetic/python','-m','src.t039.headroom_retrieve','--plan',str(path)]))
            write(path,plan);ph=retr.sha(path)
            frozen=dict(schema_version=1,experiment='T039_HEADROOM',plan_sha256=ph)
            write(runtime.freeze_path(path),frozen);fh=retr.sha(runtime.freeze_path(path))
            with patch.object(runtime,'_basic_plan',return_value=(plan,ph)), \
                 patch.object(retr,'ColQwenBackend',side_effect=AssertionError('model loading forbidden')):
                with self.assertRaisesRegex(RuntimeError,'Not a running owned encoder'):
                    retr.load_owned_plan(path,startup_wait_seconds=0)
                write(worker,dict(state='running',child_pid=os.getpid(),kind='service',plan_sha256=ph,
                    freeze_sha256=fh,command=plan['encoder']['argv']))
                with self.assertRaisesRegex(ValueError,'ownership/plan/freeze'):
                    retr.load_owned_plan(path,startup_wait_seconds=0)

    def test_guard_accounts_active_session_and_honors_stop_before_release_reserve(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);path=root/'plan.json'
            config=dict(runtime_dir=str(root),started_unix=500,deadline_unix=5000,gpu_limit_seconds=14400)
            plan=dict(config=config);write(path,plan);ph=retr.sha(path)
            write(runtime.freeze_path(path),{'synthetic':True});fh=retr.sha(runtime.freeze_path(path))
            owner=dict(session_id='owned',plan_path=str(path),child_pid=os.getpid(),wrapper_pid=999,
                       child_identity={},wrapper_identity={})
            write(root/'worker.json',dict(state='running',kind='encoder',session_id='owned',
                child_pid=os.getpid(),plan_sha256=ph,freeze_sha256=fh))
            active=dict(session_id='owned',plan_sha256=ph,kind='encoder',unix=950,
                        wrapper_pid=999,wrapper_identity={})
            with patch.object(runtime,'owned',return_value=True),patch.object(retr.time,'time',return_value=1000), \
                 patch.object(runtime,'session_totals',return_value=dict(occupied_seconds=14300,unresolved_sessions=[active])):
                with self.assertRaisesRegex(RuntimeError,'safe launch budget'):
                    retr.owned_guard(plan,ph,fh,owner,threading.Event())
            stopped=threading.Event();stopped.set()
            with self.assertRaisesRegex(RuntimeError,'stop requested'):
                retr.owned_guard({},ph,fh,{},stopped)

    def test_owned_child_checks_C_and_small_metadata_without_rehashing_weights(self):
        for count in (4,3):
            with self.subTest(C=count),tempfile.TemporaryDirectory() as directory:
                root=Path(directory);art=root/'art';art.mkdir()
                adapter,base=root/'adapter',root/'base';adapter.mkdir();base.mkdir()
                write(adapter/'adapter_config.json',dict(base_model_name_or_path=str(base)))
                write(adapter/'config.json',{'synthetic':True});write(base/'config.json',{'synthetic':True})
                weights=adapter/'adapter_model.safetensors';weights.write_bytes(b'NEVER_REHASH_IN_CHILD')
                cases=[];resources={}
                for i in range(50):
                    case=base_case(root,i);Path(case['pdf_path']).write_bytes(f'synthetic-PDF-bytes-{i}'.encode())
                    case['pdf_sha256']=retr.sha(case['pdf_path'])
                    write(case['native_index_path'],dict(pdf_path=case['pdf_path'],pdf_sha256=case['pdf_sha256'],
                        pages=[dict(page_1based=1,text='',native_text_status='unknown_no_valid_native_text')]))
                    case['native_index_sha256']=retr.sha(case['native_index_path']);cases.append(case)
                    resources[case['pdf_path']]=case['pdf_sha256'];resources[case['native_index_path']]=case['native_index_sha256']
                cases_path=write(art/'cases.jsonl',cases,True);resources[cases_path]=retr.sha(cases_path)
                for folder in (adapter,base):
                    for p in folder.iterdir():resources[str(p)]=retr.sha(p)
                path=root/'plan.json'
                plan=dict(config=dict(runtime_dir=str(root),artifact_dir=str(art),python_path='/synthetic/python'),
                    retrieval=dict(cases_path=cases_path,cases_sha256=retr.sha(cases_path),output_dir=str(art/'retrieval'),
                        encoder_path=str(adapter),encoder_base_path=str(base),rules_sha256=retr.RULES_SHA256,
                        source_certified_cases=count),encoder=dict(argv=['/synthetic/python','-m','src.t039.headroom_retrieve','--plan',str(path)]))
                write(path,plan);ph=retr.sha(path)
                sources={str(Path(m.__file__).resolve()):retr.sha(m.__file__) for m in (retr,retr.mine,runtime)}
                write(runtime.freeze_path(path),dict(schema_version=1,experiment='T039_HEADROOM',plan_sha256=ph,
                    sources=sources,resources=resources));fh=retr.sha(runtime.freeze_path(path))
                write(root/'worker.json',dict(state='running',kind='encoder',child_pid=os.getpid(),wrapper_pid=999,
                    child_identity={},wrapper_identity={},plan_sha256=ph,freeze_sha256=fh,command=plan['encoder']['argv']))
                original_sha=retr.sha
                def small_sha(p):
                    if Path(p)==weights:raise AssertionError('Child rehashed model weights')
                    return original_sha(p)
                with patch.object(runtime,'_basic_plan',return_value=(plan,ph)),patch.object(runtime,'owned',return_value=True), \
                     patch.object(retr,'ENCODER',adapter),patch.object(retr,'ENCODER_BASE',base), \
                     patch.object(retr,'sha',side_effect=small_sha),patch.dict(os.environ,{'CUDA_VISIBLE_DEVICES':'1'}), \
                     patch.object(retr,'ColQwenBackend',side_effect=AssertionError('No model loading in validation')):
                    if count==4:
                        loaded=retr.load_owned_plan(path,startup_wait_seconds=0)
                        self.assertEqual(len(loaded[4]),50)
                    else:
                        with self.assertRaisesRegex(ValueError,'C>=4'):
                            retr.load_owned_plan(path,startup_wait_seconds=0)


if __name__=='__main__':
    unittest.main()
