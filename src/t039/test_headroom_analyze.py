"""Synthetic metadata only: no actual source,QA predictions,judge or GPU."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.t039 import headroom_analyze as a
from src.t039 import headroom_grade as g


def inputs(c=48,p=48):
    cases=[dict(sample_id=f'case-{i:02d}',pdf_sha256=g.digest(['PDF',i]),question_sha256=g.digest(['question',i]))for i in range(48)]
    details=[]
    for i,case in enumerate(cases):
        certified=i<c;changed=i<p
        details.append(dict(case,status='SOURCE_CERTIFIED'if certified else'UNRESOLVED_NEUTRAL_CONTROL',
            baseline_k=8,B_pages=list(range(1,9)),R_pages=list(range(1,9)),
            O_pages=list(range(2,10))if changed else list(range(1,9)),source_swap_opportunity=changed))
    opportunity=dict(formal_cases=48,source_certified_cases=c,unresolved_neutral_cases=48-c,
        source_swap_opportunities=p,reader_necessary_conditions_passed=c>=4 and p>=4,cases=details)
    judgments=[dict(sample_id=case['sample_id'],pdf_sha256=case['pdf_sha256'],question_sha256=case['question_sha256'],
        arm=arm,score=0,normal_completion=True,
        execution_failure=False,unresolved_judge=False,judge_valid=True)for case in cases for arm in a.ARMS]
    return cases,opportunity,judgments


def score(rows,index,arm,value):
    next(r for r in rows if r['sample_id']==f'case-{index:02d}'and r['arm']==arm)['score']=value


def four_wins(rows):
    for i in range(4):score(rows,i,'O',1)


def bindings():
    return {k:g.digest(['actual',k])for k in ['reader_plan_sha256','prepared_manifest_sha256',
        'formal_complete_sha256','formal_judgments_sha256','opportunity_sha256']}


def repair(cases,bindings,ids=None,complete=True):
    return dict(schema_version=1,kind=a.REPAIR_KIND,reviewer_ids=['external_data','runtime_runner'],
        complete=complete,certified_sample_ids=ids if ids is not None else[r['sample_id']for r in cases[:4]],
        bindings=bindings,review_inputs={name:dict(path='/synthetic/'+name+'.jsonl',sha256=g.digest(name))
            for name in ['external_data','runtime_runner']})


class SummaryTests(unittest.TestCase):
    def test_numeric_pass_requires_both_comparisons_and_pending_source_is_none(self):
        cases,op,rows=inputs();four_wins(rows);result=a.summarize(cases,op,rows)
        self.assertEqual(result['status'],'PENDING_SOURCE_REPAIR_AUDIT')
        self.assertEqual(result['correct_counts'],dict(B=0,R=0,O=4))
        self.assertEqual(result['paired_comparisons']['O_minus_B']['net_gain'],4)
        self.assertEqual(result['repair_certification']['status'],'not_assessed')
        self.assertIsNone(result['repair_certification']['certified_cases'])
        self.assertEqual(len(result['per_case']),48)
    def test_net4_with_loss1_passes_but_loss2_fails(self):
        cases,op,rows=inputs()
        for i in range(5):score(rows,i,'O',1)
        for arm in ('B','R'):score(rows,10,arm,1)
        self.assertTrue(a.summarize(cases,op,rows)['numerical_gate_passed'])
        score(rows,5,'O',1)
        for arm in ('B','R'):score(rows,11,arm,1)
        result=a.summarize(cases,op,rows)
        self.assertEqual(result['paired_comparisons']['O_minus_B']['net_gain'],4)
        self.assertEqual(result['status'],'HEADROOM_GATE_FAIL_STOPPED')
        self.assertIsNone(result['repair_certification']['certified_cases'])
    def test_only_beating_B_is_not_passing_R_gate(self):
        cases,op,rows=inputs();four_wins(rows);score(rows,0,'R',1)
        result=a.summarize(cases,op,rows)
        self.assertEqual(result['paired_comparisons']['O_minus_B']['net_gain'],4)
        self.assertEqual(result['paired_comparisons']['O_minus_R']['net_gain'],3)
        self.assertEqual(result['status'],'HEADROOM_GATE_FAIL_STOPPED')
    def test_P3_is_opportunity_stop_with_no_measured_QA(self):
        cases,op,rows=inputs(c=12,p=3);result=a.summarize(cases,op)
        self.assertEqual(result['status'],'SOURCE_SWAP_OPPORTUNITY_INSUFFICIENT')
        self.assertFalse(result['qa_effects_measured']);self.assertIsNone(result['correct_counts'])
        self.assertIsNone(result['numerical_gate_passed']);self.assertIsNone(result['repair_certification']['certified_cases'])
        cases,op,_=inputs(c=3,p=3)
        self.assertEqual(a.summarize(cases,op)['status'],'SOURCE_COVERAGE_INSUFFICIENT')
    def test_unknown_source_and_unchanged_pages_cannot_be_repair_candidates(self):
        cases,op,rows=inputs(c=47,p=46);four_wins(rows)
        # Move the positive outcomes to uncertified/unchanged cases.
        score(rows,0,'O',0);score(rows,46,'O',1)
        score(rows,1,'O',0);score(rows,47,'O',1)
        result=a.summarize(cases,op,rows)
        self.assertNotIn('case-46',result['repair_candidate_sample_ids'])
        self.assertNotIn('case-47',result['repair_candidate_sample_ids'])
    def test_failed_reader_zero_retains_N_but_cannot_be_true_repair(self):
        cases,op,rows=inputs();four_wins(rows)
        failure=next(r for r in rows if r['sample_id']=='case-00'and r['arm']=='B')
        failure.update(normal_completion=False,execution_failure=True,judge_valid=False)
        result=a.summarize(cases,op,rows)
        self.assertEqual(result['formal_denominator'],48);self.assertEqual(result['execution_failures']['B'],1)
        self.assertNotIn('case-00',result['repair_candidate_sample_ids'])
    def test_missing_invalid_or_unknown_judge_never_becomes_zero(self):
        cases,op,rows=inputs();four_wins(rows)
        for edit in ('missing','unknown','none','bool','invalid'):
            changed=deepcopy(rows)
            if edit=='missing':changed.pop()
            elif edit=='unknown':changed[0]['unresolved_judge']=True
            elif edit=='none':changed[0]['score']=None
            elif edit=='bool':changed[0]['score']=False
            else:changed[0]['judge_valid']=False
            with self.subTest(edit=edit),self.assertRaises(ValueError):a.summarize(cases,op,changed)
    def test_same_sample_with_other_physicalPDF_or_question_is_rejected(self):
        cases,op,rows=inputs();four_wins(rows)
        for key in ('pdf_sha256','question_sha256'):
            changed=deepcopy(rows);changed[0][key]=g.digest(['other',key])
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'physicalPDF/question'):
                a.summarize(cases,op,changed)

    def test_metadata_output_excludes_question_prediction_GT_content(self):
        cases,op,rows=inputs();four_wins(rows)
        for r in cases:r.update(question='PRIVATE_QUESTION',answer='PRIVATE_GT',prediction='PRIVATE_PREDICTION')
        for r in rows:r.update(raw_result=dict(question='PRIVATE_QUESTION',ground_truth='PRIVATE_GT'))
        result=a.summarize(cases,op,rows);body=json.dumps(result)
        for secret in ['PRIVATE_QUESTION','PRIVATE_GT','PRIVATE_PREDICTION']:self.assertNotIn(secret,body)
    def test_external_bound_dual_source_receipt_is_required_for_final_pass(self):
        cases,op,rows=inputs();four_wins(rows);binding=bindings()
        receipt=repair(cases,binding)
        result=a.summarize(cases,op,rows,repair_receipt=receipt,expected_repair_bindings=binding)
        self.assertEqual(result['status'],'READER_NECESSARY_CONDITION_PASS')
        self.assertEqual(result['repair_certification']['certified_cases'],4)
        partial=repair(cases,binding,complete=False)
        self.assertEqual(a.summarize(cases,op,rows,repair_receipt=partial,expected_repair_bindings=binding)['status'],'PENDING_SOURCE_REPAIR_AUDIT')
        short=repair(cases,binding,ids=['case-00','case-01','case-02'])
        self.assertEqual(a.summarize(cases,op,rows,repair_receipt=short,expected_repair_bindings=binding)['status'],'HEADROOM_GATE_FAIL_STOPPED')
    def test_repair_binding_non_candidate_or_duplicate_is_rejected(self):
        cases,op,rows=inputs();four_wins(rows);binding=bindings()
        for kind in ('binding','noncandidate','duplicate','reviewer'):
            receipt=repair(cases,binding)
            if kind=='binding':receipt['bindings']={'actual':g.digest('other')}
            elif kind=='noncandidate':receipt['certified_sample_ids']=['case-47']
            elif kind=='duplicate':receipt['certified_sample_ids']=['case-00','case-00']
            else:receipt['reviewer_ids']=['external_data']
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                a.summarize(cases,op,rows,repair_receipt=receipt,expected_repair_bindings=binding)
    def test_numeric_failure_requires_no_repair_audit_and_does_not_claim0_certifications(self):
        cases,op,rows=inputs()
        result=a.summarize(cases,op,rows,repair_receipt={'bad':'unused'})
        self.assertEqual(result['status'],'HEADROOM_GATE_FAIL_STOPPED')
        self.assertEqual(result['repair_certification']['status'],'not_assessed')
        self.assertIsNone(result['repair_certification']['certified_cases'])
    def test_changed_denominator_identity_count_or_page_order_fails_closed(self):
        cases,op,rows=inputs()
        for kind in ('denominator','caseorder','P','pages'):
            cc=deepcopy(cases);oo=deepcopy(op)
            if kind=='denominator':cc.pop()
            elif kind=='caseorder':oo['cases'].reverse()
            elif kind=='P':oo['source_swap_opportunities']=47
            else:oo['cases'][0]['O_pages']=list(reversed(oo['cases'][0]['R_pages']))
            with self.subTest(kind=kind),self.assertRaises(ValueError):a.summarize(cc,oo,rows)


class DurableFormalTests(unittest.TestCase):
    def setUp(self):
        from src.t039.test_headroom_grade import fixture,FakeClient,wire
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name);self.plan=fixture()[3];self.ph=g.digest('synthetic-frozen-formal')
        self.patch=patch.object(g,'load_phase',return_value=(self.plan,self.ph,self.root));self.patch.start();self.addCleanup(self.patch.stop)
        with patch.object(g,'new_client',return_value=FakeClient(wire(1))):
            g.execute('/synthetic/frozen-reader','formal',mode='grade')
        (self.root/'formal_plan.json').write_bytes(g.encoded(self.plan))
        (self.root/'formal_freeze.json').write_bytes(g.encoded(dict(synthetic_frozen=True)))

    def test_complete_durable144_rows_are_verified_without_new_calls(self):
        with patch.object(g,'new_client',side_effect=AssertionError('No API in analysis')):
            projected,binding,inputs_=a.load_validated_formal('/synthetic/frozen-reader')
        self.assertEqual(len(projected),144);self.assertEqual(len({r['sample_id']for r in projected}),48)
        self.assertTrue(all(r['judge_valid']for r in projected))
        self.assertEqual(binding['formal_complete_sha256'],g.sha(self.root/'formal_complete.json'))

    def test_missing_logical_or_tampered_complete_receipt_cannot_report_effects(self):
        path=self.root/'formal_judgments.jsonl';original=path.read_bytes()
        rows_=g.rows(path);path.write_bytes(b''.join(g.encoded(r)+b'\n'for r in rows_[:-1]))
        with self.assertRaisesRegex(ValueError,'incomplete'):
            a.load_validated_formal('/synthetic/frozen-reader')
        path.write_bytes(original);marker=self.root/'formal_complete.json';value=json.loads(marker.read_text())
        value['score_sha256']=g.digest('not the actual judgments');marker.write_bytes(g.encoded(value))
        with self.assertRaisesRegex(ValueError,'receipt/source/hash'):
            a.load_validated_formal('/synthetic/frozen-reader')


class CliTests(unittest.TestCase):
    def test_numeric_failure_does_not_open_unused_missing_repair_receipt(self):
        from src.t039 import headroom_reader as reader
        cases,op,rows=inputs()
        with tempfile.TemporaryDirectory()as directory:
            root=Path(directory);manifest=root/'manifest.jsonl'
            manifest.write_bytes(b''.join(g.encoded(r)+b'\n'for r in cases))
            selection=root/'selection.json';selection.write_bytes(g.encoded(dict(
                artifacts={str(manifest):g.sha(manifest)},selected_questions=48,selected_physical_pdfs=48,
                selected_sample_ids=[r['sample_id']for r in cases])))
            opportunity=root/'opportunity.json';opportunity.write_bytes(g.encoded(op))
            with patch.object(a,'load_validated_formal',return_value=(rows,{},{})), \
                 patch.object(reader,'load_plan',return_value=({},'synthetic',dict(opportunity_sha256=g.sha(opportunity)))):
                result=a.analyze(selection_path=selection,manifest_path=manifest,opportunity_path=opportunity,
                    reader_plan=root/'synthetic-reader.json',repair_receipt_path=root/'missing-unused-repair.json')
            self.assertEqual(result['status'],'HEADROOM_GATE_FAIL_STOPPED')
            self.assertIsNone(result['repair_certification']['certified_cases'])

    def test_incomplete_has_no_accuracy_or_fabricated_zero_repair(self):
        with tempfile.TemporaryDirectory()as directory:
            path=Path(directory)/'summary.json'
            with patch.object(a,'analyze',side_effect=ValueError('Missing valid standing judge')):
                self.assertEqual(a.main(['--output',str(path)]),2)
            result=json.loads(path.read_text());self.assertEqual(result['status'],'RESOURCE_OR_EVALUATION_INCOMPLETE')
            self.assertIsNone(result['correct_counts']);self.assertIsNone(result['repair_certification']['certified_cases'])


if __name__=='__main__':unittest.main()
