"""Synthetic-only resource accounting checks, with no external operations."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from src.t041 import account as a


def digest(value):return hashlib.sha256(value.encode()).hexdigest()


def fixture(failed=(),format_failed=()):
    manifest={'jobs':[]};starts={};ends={};results={};judgments=[]
    judge_starts={};judge_ends={};rid_by_pid={};next_judge=0
    for split,n in [('dev',4),('interface',2),('formal',32)]:
        for i in range(n):
            sid=f'{split}-{i}';eligible=not(split=='formal'and i<10 or split=='dev'and i<2)
            for arm in a.ARMS:
                owner='B'if arm=='C'and not eligible else arm;pid=digest(sid+owner);jid=sid+':'+arm
                job=dict(job_id=jid,sample_id=sid,split=split,arm=arm,source_binding_eligible=eligible,
                    physical_request_id=pid,request_sha256=pid,payload_path='/synthetic/'+pid,
                    seed=40001,pages_for_qa=[1],input={'question':'PRIVATE_Q_SENTINEL'},
                    budget=dict(input_tokens=100,source_text_tokens=50,visual_tokens=20))
                manifest['jobs'].append(job)
                failure=(sid,owner)in failed;technical=(sid,owner)not in format_failed
                result=dict(job,execution_status='failed'if failure else'success',technical_valid=technical,
                    physical_request=owner==arm,answer_type=None if failure else'answer',
                    predicted_answer='PRIVATE_PREDICTION_SENTINEL',reason='ast_schema'if not technical else None)
                results[jid]=result
                if pid not in rid_by_pid:
                    rid='request-'+str(len(starts)+1);rid_by_pid[pid]=rid
                    starts[rid]=dict(physical_request_id=pid,split=split,attempt=1)
                    ends[rid]=dict(response_sha256=digest(pid+'response'),response_path='/synthetic/'+rid+'.bin',
                        status_code=200,final_finish_reason='stop',wire_valid=True,technical_valid=technical,
                        execution_status=result['execution_status'],usage=dict(prompt_tokens=100,completion_tokens=10,total_tokens=110),
                        elapsed_seconds=1.)
                    if not failure:
                        next_judge+=1
                        judge_starts[next_judge]=dict(split=split)
                        judge_ends[next_judge]=dict(seconds=.5,usage=dict(prompt_tokens=30,completion_tokens=5,total_tokens=35))
                    rid_by_pid[pid]=(rid,None if failure else next_judge)
                judged_id=rid_by_pid[pid][1]
                judgments.append(dict(job_id=jid,split=split,normal_completion=not failure,
                    execution_failure=failure,unresolved_judge=False,judge_request_id=judged_id,score=0))
    gpu=dict(released=True,occupied_seconds=200.,known_settled_seconds=200.)
    return manifest,starts,ends,results,judge_starts,judge_ends,judgments,gpu


class SummaryTests(unittest.TestCase):
    def test_physical_cost_once_and_all_logical_aliases_explicit(self):
        report,rows=a.summarize(*fixture())
        self.assertTrue(report['ready_to_write_final_receipts'])
        self.assertEqual((report['generation']['observed_physical'],report['generation']['observed_logical']),(102,114))
        self.assertEqual(report['generation']['logical_response_aliases'],12)
        self.assertEqual(report['generation']['usage']['total']['total_tokens'],102*110)
        self.assertEqual(report['judging']['observed_physical'],102)
        self.assertEqual(report['judging']['logical_judge_response_aliases'],12)
        self.assertEqual(report['generation']['by_split_physical'],dict(interface=6,dev=10,formal=86))
        self.assertEqual(report['generation']['by_split_logical'],dict(interface=6,dev=12,formal=96))
        self.assertEqual(sum(r['logical_alias_count']for r in rows),12)

    def test_format_and_execution_failures_separate_and_known_zero_not_judged(self):
        data=fixture(failed={('formal-10','C'),('formal-11','B')},format_failed={('formal-10','C')})
        report,_=a.summarize(*data)
        groups={(r['split'],r['arm']):r for r in report['generation']['by_split_arm']}
        self.assertEqual(groups['formal','C']['format_failures'],1)
        self.assertEqual(groups['formal','B']['execution_failures'],1)
        self.assertEqual(report['judging']['known_failure_zero_overlays'],2)
        self.assertEqual(report['judging']['observed_physical'],100)
        self.assertEqual(report['judging']['observed_logical'],114)

    def test_neutral_failed_BC_has_two_overlays_and_one_physical_failure(self):
        report,rows=a.summarize(*fixture(failed={('formal-0','B')}))
        self.assertEqual(report['judging']['known_failure_zero_overlays'],2)
        self.assertEqual(report['judging']['logical_judge_response_aliases'],11)
        failed=[r for r in rows if not r['normal_completion']]
        self.assertEqual(len(failed),1);self.assertEqual(failed[0]['logical_arms'],['B','C'])

    def test_missing_usage_unknown_and_known_subtotal_retained(self):
        data=list(fixture());data[2][next(iter(data[2]))]['usage']=None
        report,_=a.summarize(*data)
        self.assertIsNone(report['generation']['usage']['total']['total_tokens'])
        self.assertEqual(report['generation']['usage']['known_subtotal']['total_tokens'],101*110)
        self.assertFalse(report['token_usage_complete'])
        self.assertTrue(report['ready_to_write_final_receipts'])

    def test_incomplete_rows_or_unreleased_GPU_cannot_create_complete_account(self):
        data=list(fixture());data[3].pop(next(iter(data[3])))
        report,_=a.summarize(*data)
        self.assertFalse(report['ready_to_write_final_receipts']);self.assertEqual(report['generation']['missing_logical'],1)
        data=list(fixture());data[-1]=dict(released=False,occupied_seconds=None,known_settled_seconds=0.)
        report,_=a.summarize(*data)
        self.assertFalse(report['ready_to_write_final_receipts']);self.assertIsNone(report['gpu']['occupied_seconds'])

    def test_unknown_judge_and_unsettled_HTTP_fail_closed(self):
        data=list(fixture());data[6][0]['unresolved_judge']=True
        with self.assertRaisesRegex(ValueError,'Unknown judge'):a.summarize(*data)
        data=list(fixture());data[2].pop(next(iter(data[2])))
        with self.assertRaisesRegex(ValueError,'Unsettled'):a.summarize(*data)

    def test_anonymous_rows_do_not_copy_question_answer_or_sample_identity(self):
        report,rows=a.summarize(*fixture())
        text=json.dumps([report,rows])
        self.assertNotIn('PRIVATE_Q_SENTINEL',text);self.assertNotIn('PRIVATE_PREDICTION_SENTINEL',text)
        self.assertNotIn('formal-0',text);self.assertNotIn('sample_id',text)
        self.assertNotIn('predicted_answer',text);self.assertIsNone(report['accuracy_by_arm'])


class CLITests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.plan=Path(self.tmp.name)/'reader_plan.json'
        self.stdout=contextlib.redirect_stdout(io.StringIO());self.stdout.__enter__();self.addCleanup(self.stdout.__exit__,None,None,None)

    def test_incomplete_and_check_modes_never_write_final_artifacts(self):
        report,rows=a.summarize(*fixture());report['ready_to_write_final_receipts']=False;report['status']='INCOMPLETE'
        with patch.object(a,'account',return_value=(report,rows)):
            self.assertEqual(a.main(['--plan',str(self.plan)]),2)
        self.assertFalse((self.plan.parent/'accounting.json').exists())
        report['ready_to_write_final_receipts']=True;report['status']='COMPLETE'
        with patch.object(a,'account',return_value=(report,rows)):
            self.assertEqual(a.main(['--plan',str(self.plan),'--check']),0)
        self.assertFalse((self.plan.parent/'accounting.json').exists())

    def test_complete_final_outputs_reproduce_identical_bytes(self):
        report,rows=a.summarize(*fixture())
        with patch.object(a,'account',return_value=(report,rows)):
            self.assertEqual(a.main(['--plan',str(self.plan)]),0)
            body=(self.plan.parent/'accounting.json').read_bytes()
            self.assertEqual(a.main(['--plan',str(self.plan)]),0)
        self.assertEqual((self.plan.parent/'accounting.json').read_bytes(),body)
        self.assertEqual(len((self.plan.parent/'generation_outcomes.jsonl').read_bytes().splitlines()),102)

    def test_invalid_inputs_have_unknown_counts_and_no_final_file(self):
        with patch.object(a,'account',side_effect=RuntimeError('Synthetic unknown HTTP')):
            self.assertEqual(a.main(['--plan',str(self.plan)]),2)
        self.assertFalse((self.plan.parent/'accounting.json').exists())


class GradingReceiptTests(unittest.TestCase):
    def test_real_fakewire_replay_and_completed_journal_prefix_binding(self):
        from src.t041 import grade as g
        from src.t041.test_grade import plan_for,FakeClient
        with tempfile.TemporaryDirectory()as tmp:
            directory=Path(tmp);phase=plan_for('formal',alias_cb=False)
            pp=directory/'formal_plan.json';pp.write_bytes(g.encoded(phase)+b'\n');ph=g.sha(pp)
            (directory/'formal_freeze.json').write_text('{}')
            with patch.object(g,'load_phase',return_value=(phase,ph,directory)),patch.object(g,'new_client',return_value=FakeClient()):
                g.execute('/synthetic/reader','formal',mode='grade')
            config={'config':{'deadline_unix':phase['deadline_unix']}}
            with patch.object(g,'load_phase',return_value=(phase,ph,directory)), \
                 patch.object(a.runtime,'_basic_plan',return_value=(config,'f'*64)):
                starts,ends,rows,complete,_=a._grading('/synthetic/reader',directory)
                self.assertEqual((len(starts),len(ends),len(rows)),(96,96,96))
                self.assertTrue(complete['formal'])
                marker=directory/'formal_complete.json';old=marker.read_bytes();value=json.loads(old)
                value.update(cumulative_physical_judge_requests=0,journal_sha256=hashlib.sha256(b'').hexdigest())
                marker.write_text(json.dumps(value))
                with self.assertRaisesRegex(ValueError,'phase boundary|omits referenced'):a._grading('/synthetic/reader',directory)
                value=json.loads(old)
                value['journal_sha256']='0'*64;marker.write_text(json.dumps(value))
                with self.assertRaisesRegex(ValueError,'prefix journal SHA'):a._grading('/synthetic/reader',directory)
                marker.write_bytes(old)
                anchor=directory/'journal_anchor.json';value=json.loads(anchor.read_bytes());value['sha256']='0'*64
                anchor.write_text(json.dumps(value))
                with self.assertRaisesRegex(ValueError,'anchor prefix'):a._grading('/synthetic/reader',directory)


class GPUSettlementTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.plan=Path(self.tmp.name)/'reader_plan.json';self.ledger=self.plan.parent/'gpu_sessions.jsonl'
        self.ph='a'*64
        self.config=dict(gpu_id=0,gpu_limit_seconds=14400,deadline_unix=20000)
        self.record=dict(state='released',child_identity=dict(pgid=123))
        self.status=dict(record=self.record,record_matches_plan=True,live_child=False,live_wrapper=False)
        self.events=[];self.session('final',1000,1200,200)

    def session(self,sid,began,ended,occupied):
        common=dict(experiment='T041',plan_sha256=self.ph,kind='service',gpu_id=0,session_id=sid)
        self.events.extend([dict(common,event='start',unix=began),dict(common,event='end',unix=ended,
            occupied_seconds=occupied,process_group_released=True)])
        self.ledger.write_bytes(b''.join(a.runtime.encoded(r)+b'\n'for r in self.events))
        self.record['settled_ledger_sha256']=a.runtime.sha(self.ledger)

    def check(self):
        with patch.object(a.runtime,'_basic_plan',return_value=({'config':self.config},self.ph)), \
             patch.object(a.runtime,'status',return_value=self.status), \
             patch.object(a.runtime,'group_members',return_value={}):
            return a._gpu(self.plan)

    def test_valid_release_and_exact_resource_boundaries(self):
        self.assertEqual(self.check()['occupied_seconds'],200)
        self.events=[];self.session('at-boundary',1000,15400,14400)
        self.config['deadline_unix']=15400
        self.assertTrue(self.check()['released'])

    def test_truncating_a_settled_prior_session_cannot_undercount_cost(self):
        self.session('second',1300,1500,200)
        self.ledger.write_bytes(b''.join(a.runtime.encoded(r)+b'\n'for r in self.events[2:]))
        with self.assertRaisesRegex(ValueError,'settled GPU ledger differ'):self.check()

    def test_settled_cost_above_the_original_cap_is_rejected(self):
        self.events=[];self.session('over-cap',1000,15400.1,14400.1)
        with self.assertRaisesRegex(ValueError,'occupancy exceeds'):self.check()

    def test_shutdown_after_original_deadline_is_rejected(self):
        self.config['deadline_unix']=1199
        with self.assertRaisesRegex(ValueError,'release exceeded'):self.check()


    def test_manual_upper_bound_and_exact_sessions_remain_distinct(self):
        self.events[-1]['occupied_seconds_is_upper_bound']=True
        self.ledger.write_bytes(b''.join(a.runtime.encoded(r)+b'\n'for r in self.events))
        self.record['settled_ledger_sha256']=a.runtime.sha(self.ledger)
        upper=self.check()
        self.assertEqual(upper['cost_kind'],'conservative_upper_bound')
        self.assertEqual((upper['occupied_seconds_lower_bound'],upper['occupied_seconds_upper_bound']),(0,200))
        self.session('exact-second',1300,1350,50)
        mixed=self.check()
        self.assertEqual((mixed['exact_settled_seconds'],mixed['upper_bound_settled_seconds']),(50,200))
        self.assertEqual((mixed['exact_session_count'],mixed['upper_bound_session_count']),(1,1))
        self.assertEqual((mixed['occupied_seconds_lower_bound'],mixed['occupied_seconds_upper_bound']),(50,250))
        self.assertTrue(mixed['occupied_seconds_is_upper_bound'])

    def test_nonboolean_upper_bound_marker_is_rejected(self):
        self.events[-1]['occupied_seconds_is_upper_bound']='true'
        self.ledger.write_bytes(b''.join(a.runtime.encoded(r)+b'\n'for r in self.events))
        self.record['settled_ledger_sha256']=a.runtime.sha(self.ledger)
        with self.assertRaisesRegex(ValueError,'marker must be boolean'):self.check()


class RecoveryMetadataTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.repo=self.root/'results';self.repo.mkdir()
        self.art=self.root/'artifacts';self.plan=self.repo/'reader_plan.json';self.plan.write_text('{}')
        self.adapter=self.root/'src/t041/recovery.py'
        self.protocol=self.root/'research/protocols/T041_record_recovery.md'
        for path in (self.adapter,self.protocol):path.parent.mkdir(parents=True,exist_ok=True);path.write_text('Synthetic source')
        evidence=self.art/'recovery/evidence.json';evidence.parent.mkdir(parents=True);evidence.write_text('{}')
        archive=evidence.parent/'unresolved_worker.json';archive.write_text('{"state":"unresolved"}')
        review=self.repo/'settlement_review.json';review.write_text(json.dumps(dict(evidence_path=str(evidence),
            evidence_sha256=a.runtime.sha(evidence),original_worker_sha256=a.runtime.sha(archive))))
        settlement=self.repo/'recovery_settlement_applied.json';self.old_worker=digest('old released worker')
        settlement.write_text(json.dumps(dict(review_path=str(review),review_sha256=a.runtime.sha(review),released_worker_sha256=self.old_worker)))
        worker=self.repo/'worker.json';worker.write_text('{"state":"new released worker"}')
        journal=self.repo/'requests.jsonl';journal.write_bytes(b'{"original":1}\n')
        prefix=a.runtime.sha(journal);journal.write_bytes(journal.read_bytes()+b'{"appended":2}\n')
        self.frozen=dict(experiment='T041',scientific_changes=False,reader_plan_sha256=a.runtime.sha(self.plan),
            source_sha256={str(p):a.runtime.sha(p)for p in (self.adapter,self.protocol)},
            pre_resume_input_sha256={str(journal):prefix,str(worker):self.old_worker,str(settlement):a.runtime.sha(settlement)})
        self.freeze=self.repo/'recovery_freeze.json';self.freeze.write_text(json.dumps(self.frozen))
        (self.repo/'recovery_start.json').write_text(json.dumps(dict(reader_plan_sha256=a.runtime.sha(self.plan),
            recovery_freeze_sha256=a.runtime.sha(self.freeze))))

    def bind(self,installed=True):
        def wrapped(*args,**kwargs):return None
        wrapped.t041_json_boundary_recovery=installed
        with patch.object(a.runtime,'ROOT',self.root),patch.object(a.runtime,'ARTIFACT_DIR',self.art), \
             patch.object(a.runner,'_result',wrapped):
            return a.recovery_binding(self.plan)

    def test_registered_adapter_binds_old_prefix_and_current_receipts(self):
        context,bindings,sources=self.bind()
        self.assertTrue(context['record_only'])
        self.assertEqual(context['original_append_only_prefixes'][str(self.repo/'requests.jsonl')]['lines'],1)
        self.assertEqual(context['superseded_worker_fingerprints'][str(self.repo/'worker.json')],self.old_worker)
        self.assertIn(str(self.protocol),sources);self.assertIn(str(self.freeze),bindings)
        self.assertIn('-m src.t041.recovery account --plan ',a.reproduction_command(self.plan,True))

    def test_changed_old_prefix_or_uninstalled_adapter_cannot_claim_recovery(self):
        with self.assertRaisesRegex(ValueError,'entry point'):self.bind(False)
        (self.repo/'requests.jsonl').write_bytes(b'{"changed":1}\n{"appended":2}\n')
        with self.assertRaisesRegex(ValueError,'prefix changed'):self.bind()

    def test_registered_recovery_source_change_is_rejected(self):
        self.adapter.write_text('Changed synthetic source')
        with self.assertRaisesRegex(ValueError,'recovery source changed'):self.bind()


if __name__=='__main__':unittest.main()
