"""Synthetic-only T041 outcome/identity analysis tests, with no model calls."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from src.t041 import analyze as a
from src.t041 import grade as g


def fixture(wins=0,loss_a=0,loss_b=0):
    cases=[];judgments=[];rid=0
    for i in range(32):
        sid=f'synthetic-{i:02d}';eligible=i<22
        case=dict(sample_id=sid,pdf_sha256=g.digest(['pdf',i]),question_sha256=g.digest(['question',i]),source_binding_eligible=eligible)
        cases.append(case)
        scores={'A':0,'B':0,'C':int(i<wins)}
        if wins<=i<wins+loss_a:scores['A']=1
        if wins+loss_a<=i<wins+loss_a+loss_b:scores['B']=1
        for arm in ('A','B','C'):
            physical=f'{sid}:{"B" if not eligible and arm=="C" else arm}'
            if eligible or arm!='C':rid+=1
            row=dict(case,arm=arm,score=scores[arm],normal_completion=True,technical_valid=True,wire_valid=True,
                     execution_failure=False,unresolved_judge=False,judge_valid=True,
                     physical_request_id=g.digest(['request',physical]),response_sha256=g.digest(['response',physical]),
                     judge_key=g.digest(['judge',physical]),judge_request_id=rid)
            judgments.append(row)
    return cases,judgments


def repair(cases,ids,complete=True):
    keys=['reader_plan_sha256','prepared_manifest_sha256','reader_formal_complete_sha256',
          'formal_grading_complete_sha256','formal_judgments_sha256','selection_sha256','cases_metadata_sha256']
    bindings={k:g.digest(k)for k in keys};by_id={r['sample_id']:r for r in cases}
    receipt=dict(schema_version=1,kind=a.REPAIR_KIND,reviewer_ids=['external_data','runtime_runner'],complete=complete,
                 bindings=bindings,review_inputs={name:dict(path=f'/synthetic/{name}.jsonl',sha256=g.digest(name))for name in ('external_data','runtime_runner')},
                 certifications=[dict(**{k:by_id[sid][k]for k in a.IDENTITY},mechanism='operand_copy',
                                      reviewer_confirmations={'external_data':'yes','runtime_runner':'yes'})for sid in ids])
    return receipt,bindings


class SummaryTests(unittest.TestCase):
    def test_numerical_failure_needs_no_source_audit_and_none_is_not_zero(self):
        cases,rows=fixture();result=a.summarize(cases,rows,repair_receipt={'broken':'ignored'})
        self.assertEqual(result['status'],'PILOT_GATE_FAIL_STOPPED');self.assertIsNone(result['repair_certification']['certified_cases'])
        self.assertEqual(result['correct_counts'],{'A':0,'B':0,'C':0});self.assertFalse(result['numerical_gate_passed'])
    def test_three_net_wins_over_both_baselines_only_pending(self):
        cases,rows=fixture(wins=3);result=a.summarize(cases,rows)
        self.assertEqual(result['status'],'PENDING_SOURCE_REPAIR_AUDIT');self.assertEqual(result['correct_counts'],{'A':0,'B':0,'C':3})
        self.assertEqual(result['paired_comparisons']['C_minus_B']['net_gain'],3)
        self.assertEqual(len(result['repair_candidate_sample_ids']),3);self.assertIsNone(result['repair_certification']['certified_cases'])
    def test_both_net_three_and_both_loss_at_most_one_are_required(self):
        for kwargs in [dict(wins=3,loss_a=1),dict(wins=3,loss_b=1),dict(wins=5,loss_a=2),dict(wins=5,loss_b=2)]:
            with self.subTest(kwargs=kwargs):self.assertEqual(a.summarize(*fixture(**kwargs))['status'],'PILOT_GATE_FAIL_STOPPED')
        self.assertEqual(a.summarize(*fixture(wins=4,loss_a=1,loss_b=1))['status'],'PENDING_SOURCE_REPAIR_AUDIT')
    def test_full32_96_denominator_and_no_duplicate_or_missing_arm(self):
        cases,rows=fixture()
        for c,r in [(cases[:-1],rows),(cases,rows[:-1]),(cases,rows[:-1]+[rows[0]])]:
            with self.assertRaises(ValueError):a.summarize(c,r)
    def test_question_pdf_and_eligibility_identity_must_match(self):
        cases,rows=fixture()
        for key,value in [('question_sha256',g.digest('other')),('pdf_sha256',g.digest('other')),('source_binding_eligible',False)]:
            changed=deepcopy(rows);changed[0][key]=value
            with self.assertRaisesRegex(ValueError,'identity|differs'):a.summarize(cases,changed)
        changed=deepcopy(cases);changed[0]['source_binding_eligible']=False
        with self.assertRaisesRegex(ValueError,'22 eligible'):a.summarize(changed,rows)
    def test_invalid_judge_never_silently_becomes_wrong(self):
        cases,rows=fixture()
        for change in [{'score':None},{'unresolved_judge':True},{'judge_valid':False},{'score':False},{'judge_request_id':None}]:
            changed=deepcopy(rows);changed[0].update(change)
            with self.assertRaises(ValueError):a.summarize(cases,changed)
    def test_execution_failure_zero_overlay_keeps_denominator_and_excludes_candidate(self):
        cases,rows=fixture(wins=3);rows[0].update(normal_completion=False,technical_valid=True,execution_failure=True,
                                               score=0,judge_valid=False,judge_key=None,judge_request_id=None)
        result=a.summarize(cases,rows)
        self.assertEqual(result['execution_failures']['A'],1);self.assertEqual(result['formal_denominator'],32)
        self.assertEqual(len(result['repair_candidate_sample_ids']),2)
        rows[0]['score']=1
        with self.assertRaisesRegex(ValueError,'zero overlay'):a.summarize(cases,rows)
    def test_wire_infrastructure_failure_is_incomplete_even_with_explicit_zero(self):
        cases,rows=fixture();rows[0].update(normal_completion=False,technical_valid=False,wire_valid=False,
            execution_failure=True,score=0,judge_valid=False,judge_key=None,judge_request_id=None)
        with self.assertRaisesRegex(ValueError,'Infrastructure'):a.summarize(cases,rows)
    def test_neutral_CB_requires_exact_raw_and_judge_identity(self):
        cases,rows=fixture();c_index=22*3+2
        for key,value in [('response_sha256',g.digest('other')),('physical_request_id',g.digest('other')),
                          ('judge_key',g.digest('other')),('judge_request_id',999),('score',1)]:
            changed=deepcopy(rows);changed[c_index][key]=value
            with self.assertRaisesRegex(ValueError,'Neutral C/B'):a.summarize(cases,changed)
    def test_output_contains_no_question_answer_or_prediction(self):
        result=a.summarize(*fixture(wins=3))
        def check(obj):
            if isinstance(obj,dict):
                self.assertFalse(set(obj)&{'question','answer','predicted_answer','ground_truth','raw_result','source_witness'})
                for value in obj.values():check(value)
            elif isinstance(obj,list):
                for value in obj:check(value)
        check(result)


class RepairTests(unittest.TestCase):
    def test_only_bound_dual_certification_of_three_can_pass(self):
        cases,rows=fixture(wins=3);ids=[r['sample_id']for r in cases[:3]];receipt,bindings=repair(cases,ids)
        result=a.summarize(cases,rows,repair_receipt=receipt,expected_repair_bindings=bindings)
        self.assertEqual(result['status'],'READER_EXECUTION_PILOT_PASS');self.assertEqual(result['repair_certification']['certified_cases'],3)
        receipt['complete']=False
        self.assertEqual(a.summarize(cases,rows,repair_receipt=receipt,expected_repair_bindings=bindings)['status'],'PENDING_SOURCE_REPAIR_AUDIT')
        receipt['complete']=True;receipt['certifications'].pop()
        self.assertEqual(a.summarize(cases,rows,repair_receipt=receipt,expected_repair_bindings=bindings)['status'],'PILOT_GATE_FAIL_STOPPED')
    def test_non_candidate_wrong_identity_binding_or_mechanism_rejected(self):
        cases,rows=fixture(wins=3);receipt,bindings=repair(cases,[r['sample_id']for r in cases[:3]])
        changes=[lambda r:r['bindings'].update(reader_plan_sha256=g.digest('different')),
                 lambda r:r['certifications'][0].update(mechanism='generic_more_reasoning'),
                 lambda r:r['certifications'][0].update(question_sha256=g.digest('other')),
                 lambda r:r['certifications'][0].update(sample_id=cases[25]['sample_id']),
                 lambda r:r['certifications'][0]['reviewer_confirmations'].update(runtime_runner='unknown'),
                 lambda r:r['review_inputs']['runtime_runner'].update(path=r['review_inputs']['external_data']['path'])]
        for change in changes:
            changed=deepcopy(receipt);change(changed)
            with self.assertRaises(ValueError):a.summarize(cases,rows,repair_receipt=changed,expected_repair_bindings=bindings)


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
    def test_unused_broken_repair_path_not_read_after_numeric_failure(self):
        paths=[]
        for name in ('selection','receipt','metadata','preparation'):
            p=self.root/name;p.write_text('{}');paths.append(p)
        cases,rows=fixture();bindings={k:g.digest(k)for k in ('reader_plan_sha256','prepared_manifest_sha256',
             'reader_formal_complete_sha256','formal_grading_complete_sha256','formal_judgments_sha256')}
        with patch.object(a,'fixed_metadata',return_value=cases),patch.object(a,'load_validated_formal',return_value=(rows,bindings,{})):
            result=a.analyze('/synthetic/reader',repair_receipt_path=self.root/'DOES_NOT_EXIST',
                             selection_path=paths[0],receipt_path=paths[1],metadata_path=paths[2],preparation_path=paths[3])
        self.assertEqual(result['status'],'PILOT_GATE_FAIL_STOPPED')
    def test_cli_incomplete_has_no_fake_effect_or_source_count(self):
        output=self.root/'summary.json'
        with patch.object(a,'analyze',side_effect=RuntimeError('Unresolved synthetic judge')):
            code=a.main(['--reader-plan','/synthetic/reader','--output',str(output)])
        result=json.loads(output.read_text());self.assertEqual(code,2);self.assertFalse(result['valid_effects_estimate_available'])
        self.assertIsNone(result['correct_counts']);self.assertIsNone(result['repair_certification']['certified_cases'])
    def test_fixed_metadata_hashes_and_exact_question_join(self):
        cases,_=fixture();selected=[];metadata=[]
        for i in range(38):
            formal=i>=6;source=cases[i-6]if formal else dict(sample_id=f'dev-{i}',pdf_sha256=g.digest(['dev',i]),question_sha256=g.digest(['q',i]))
            row={k:source[k]for k in a.IDENTITY}|dict(split='formal'if formal else('dev'if i<4 else'interface'))
            selected.append(row);metadata.append(dict(row,numeric_token_count=1 if formal and source['source_binding_eligible']else 0))
        sp=self.root/'selection.json';sp.write_text(json.dumps(dict(cases=selected)))
        mp=self.root/'metadata.jsonl';mp.write_bytes(b''.join(g.encoded(r)+b'\n'for r in metadata))
        rp=self.root/'receipt.json';rp.write_text(json.dumps(dict(public_selection_sha256=g.sha(sp))))
        pp=self.root/'preparation.json';pp.write_text(json.dumps(dict(selection_receipt_sha256=g.sha(rp),cases_metadata_sha256=g.sha(mp))))
        self.assertEqual(a.fixed_metadata(sp,rp,mp,pp),cases)
        changed=deepcopy(selected);changed[6]['question_sha256']=g.digest('other');sp.write_text(json.dumps(dict(cases=changed)))
        rp.write_text(json.dumps(dict(public_selection_sha256=g.sha(sp))));pp.write_text(json.dumps(dict(selection_receipt_sha256=g.sha(rp),cases_metadata_sha256=g.sha(mp))))
        with self.assertRaisesRegex(ValueError,'metadata/selection'):a.fixed_metadata(sp,rp,mp,pp)
    def test_strict_durable_formal_replay_and_corrupted_score_rejected(self):
        from src.t041 import runner
        from src.t041.test_grade import fixture as grade_fixture,FakeClient
        jobs,results,adapters,labels=grade_fixture(alias_cb=False)
        cases=[]
        for i in range(32):
            batch=jobs[i*3:i*3+3];eligible=i<22
            for job in batch:job['source_binding_eligible']=eligible
            if not eligible:
                b,c=batch[1:];c.update(physical_request_id=b['physical_request_id'],request_sha256=b['request_sha256'])
                results[c['job_id']].update(physical_request_id=b['physical_request_id'],request_sha256=b['request_sha256'],
                    response_sha256=results[b['job_id']]['response_sha256'])
            cases.append({k:batch[0][k]for k in a.IDENTITY}|dict(source_binding_eligible=eligible))
        logical,tasks=g.build_tasks(jobs,results,adapters,'formal',labels)
        reader_dir=self.root/'reader';reader_dir.mkdir();reader_marker=reader_dir/'formal_complete.json';reader_marker.write_text('{"synthetic":true}')
        plan=dict(logical_items=logical,physical_judgments=tasks,deadline_unix=time.time()+1000,started_unix=time.time()-100,
                  reader_plan_sha256=g.digest('reader'),prepared_manifest_sha256=g.digest('manifest'),
                  reader_completion_sha256=g.sha(reader_marker),native_adapters_sha256=g.digest('adapters'),native_labels_sha256=g.digest('labels'),split='formal')
        directory=self.root/'grading';directory.mkdir();phase=directory/'formal_plan.json';phase.write_bytes(g.encoded(plan)+b'\n');ph=g.sha(phase)
        (directory/'formal_freeze.json').write_text(json.dumps(dict(phase_plan_sha256=ph)))
        with patch.object(g,'load_phase',return_value=(plan,ph,directory)),patch.object(g,'new_client',return_value=FakeClient()):
            g.execute('/synthetic/reader-plan','formal',mode='grade')
        reader_plan=dict(reader=dict(output_dir=str(reader_dir)))
        with patch.object(g,'load_phase',return_value=(plan,ph,directory)), \
             patch.object(runner,'load_plan',return_value=(reader_plan,plan['reader_plan_sha256'],dict(jobs=jobs))):
            projected,bindings,resources=a.load_validated_formal('/synthetic/reader-plan')
            self.assertEqual(len(projected),96);self.assertEqual(a.summarize(cases,projected)['neutral_C_equals_B_cases'],10)
            self.assertEqual(bindings['reader_formal_complete_sha256'],g.sha(reader_marker))
            score_path=directory/'formal_judgments.jsonl';saved=g.rows(score_path);saved[0]['score']=0
            score_path.write_bytes(b''.join(g.encoded(row)+b'\n'for row in saved))
            with self.assertRaisesRegex(ValueError,'invalid judge'):a.load_validated_formal('/synthetic/reader-plan')


if __name__=='__main__':unittest.main()
