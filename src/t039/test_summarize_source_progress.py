"""Synthetic records only: no source interpretation, model or actual reviews."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from src.t039 import summarize_source_progress as summary


def write(path, value, jsonl=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(v, sort_keys=True) + '\n' for v in value)
                    if jsonl else json.dumps(value, sort_keys=True))
    return str(path.resolve())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixture(root, unknown_control=False):
    reviewers = ['independent-a', 'independent-b']
    pdfs = {x: summary._digest(x) for x in 'abc'}
    ids = [f'candidate-{i}' for i in range(1, 6)]
    definitions = [('q1', 'a'), ('q2', 'a'), ('q3', 'b'), ('q4', 'a'), ('q5', 'c')]
    manifest = [dict(candidate_id=cid, candidate_sha256=summary._digest(cid),
        review_position=i + 1, review_input_path=str(root / f'packet-{i}.json'),
        review_input_sha256=summary._digest(['packet', i])) for i, cid in enumerate(ids)]
    manifest_path = write(root / 'manifest.jsonl', manifest, True)
    cohort_path = write(root / 'cohort.jsonl', [{'question': 'PRIVATE_QUESTION_MUST_NOT_COPY'}], True)
    candidates_path = write(root / 'candidates.jsonl', [{'answer': 'PRIVATE_ANSWER_MUST_NOT_COPY'}], True)
    files = {manifest_path: sha(manifest_path), cohort_path: sha(cohort_path), candidates_path: sha(candidates_path)}
    views = [(('a', 1), ('a', 2)), (('a', 2), ('a', 3)),
             (('b', 1), ('b', 2)), (('a', 2), ('a', 4))]
    provenance_paths = []
    for batch in (1, 2):
        lo, hi = (batch - 1) * 2 + 1, batch * 2
        entries = []
        for ri, reviewer in enumerate(reviewers):
            records = []
            page_keys = set()
            for i in range(lo - 1, hi):
                page_records = []
                for doc, page in views[i]:
                    image = root / f'image-{doc}-{page}.png'
                    image.write_bytes(f'bound synthetic image {doc} {page}'.encode())
                    page_keys.add((doc, page))
                    page_records.append(dict(pdf_sha256=pdfs[doc], page_id=page,
                        render_path=str(image), render_sha256=sha(image)))
                records.append(dict(candidate_id=ids[i], candidate_sha256=manifest[i]['candidate_sha256'],
                    review_input_path=manifest[i]['review_input_path'], review_input_sha256=manifest[i]['review_input_sha256'],
                    reviewer_id=reviewer, review_session_id=f'{reviewer}-batch-{batch}',
                    independence=dict(other_review_seen=False,used_automatic_label_as_judgment=False,review_is_independent=True),
                    viewed_pages=page_records, notes='PRIVATE_SOURCE_WITNESS_MUST_NOT_COPY'))
            review_path = write(root / f'{reviewer}.batch{batch}.jsonl', records, True)
            files[review_path] = sha(review_path)
            common = dict(reviewer_id=reviewer, reviewed_items=len(records))
            if ri == 0:
                receipt = dict(common, output_path=review_path, output_sha256=sha(review_path),
                    positions=[lo, hi], shared_packet_manifest_sha256=sha(manifest_path),
                    review_session_id=f'{reviewer}-batch-{batch}', cost_scope=dict(
                        new_inference_API_calls=0,QA_answer_generation_calls=0,QA_judge_calls=0,training_calls=0,GPU_calls=0))
                if batch == 1:
                    receipt.update(source_review_started_at_utc=None,
                        source_review_completed_at_utc='2026-10-26T00:01:00+08:00')
                else:
                    receipt.update(source_review_started_at_utc='2026-10-26T00:02:00+08:00',
                        source_review_completed_at_utc='2026-10-26T00:02:30+08:00', source_review_elapsed_seconds=30)
            else:
                receipt = dict(common, review_path=review_path, review_sha256=sha(review_path),
                    review_positions=list(range(lo, hi + 1)), packet_manifest_sha256=sha(manifest_path),
                    experiment_inference_api_requests=0, model_services_launched=0, gpu_operations=0)
                if batch == 1:
                    receipt.update(source_review_exact_start_was_pre_recorded=False,
                        first_persisted_source_judgment_at_utc='2026-10-26T00:00:50+08:00',
                        last_source_judgment_at_utc='2026-10-26T00:00:55+08:00',first_to_last_judgment_wall_seconds=5)
                else:
                    receipt.update(source_review_started_at_utc='2026-10-26T00:02:00+08:00',
                        source_review_finished_at_utc='2026-10-26T00:02:20+08:00', source_review_wall_seconds=20,
                        start_record_preceded_first_packet_open=True)
            receipt_path = write(root / f'{reviewer}.batch{batch}.receipt.json', receipt)
            entries.append(dict(id=reviewer,rows=len(records),review_path=review_path,review_sha256=sha(review_path),
                receipt_path=receipt_path,receipt_sha256=sha(receipt_path),unique_viewed_pages=len(page_keys),
                unique_pdfs=len({p[0] for p in page_keys})))
        provenance_paths.append(write(root / f'provenance{batch}.json',
            dict(batch=batch,positions_inclusive=[lo,hi],reviewers=entries)))
    decisions = []
    for i, (qid, pdf) in enumerate(definitions):
        decision = dict(candidate_id=ids[i], sample_id=qid, pdf_sha256=pdfs[pdf],
            status='certified' if i < 3 else 'unknown',same_answer=i < 2,nonlexical=i in (0, 2))
        if i < 3:
            decision['lexical_controls'] = dict(testable=True,bm25_separates=i == 1,presence_separates=False)
        if i == 1 and unknown_control:
            decision['lexical_controls']['bm25_separates'] = None
        decisions.append(decision)
    report = dict(expected_reviewers=reviewers,integrity_errors=[],input_sha256=files,
        audit_source_sha256=sha(summary.ROOT/'src/t039/audit.py'),decisions=decisions,
        counts=dict(cohort_questions=5,cohort_pdfs=3,candidate_pairs=5,review_rows=8,certified_pairs=3,
            certified_pdfs=2,same_answer_pairs=2,nonlexical_pairs=2),
        cheap_control_report=dict(certified_pairs=3,both_controls_known_pairs=2 if unknown_control else 3,
            bm25_separates=0 if unknown_control else 1,presence_separates=0,either_control_separates=0 if unknown_control else 1),
        passed=False,status='DATA_GATE_FAIL_STOP',gates=dict(certified_pairs=False))
    audit_path=write(root/'audit.json',report)
    execution_path=write(root/'execution.json',dict(audit_path=audit_path,audit_sha256=sha(audit_path),
        exit_code=2,review_positions_inclusive=[1,4]))
    return dict(audit_path=audit_path,execution_path=execution_path,
        packet_manifest_path=manifest_path,provenance_paths=provenance_paths)


class SourceProgressTests(unittest.TestCase):
    def test_groups_pair_question_pdf_and_cheap_control_intersections(self):
        with tempfile.TemporaryDirectory() as directory:
            report=summary.summarize(**fixture(Path(directory)))
        groups=report['groups']
        for name,expected in [('certified',(3,3,2)),('same_answer',(2,2,1)),
                ('nonlexical',(2,2,2)),('same_answer_and_nonlexical',(1,1,1))]:
            self.assertEqual(tuple(groups[name][k] for k in ('pairs','questions','physical_pdfs')),expected)
        self.assertEqual(groups['certified']['cheap_controls']['either_separates']['pairs'],1)
        self.assertEqual(groups['same_answer']['cheap_controls']['either_separates']['pairs'],1)
        self.assertEqual(groups['nonlexical']['cheap_controls']['neither_separates_when_both_known']['pairs'],2)

    def test_unknown_controls_never_become_unseparated_hard_pairs(self):
        with tempfile.TemporaryDirectory() as directory:
            report=summary.summarize(**fixture(Path(directory),unknown_control=True))
        controls=report['groups']['same_answer']['cheap_controls']
        self.assertEqual(controls['at_least_one_control_unknown']['pairs'],1)
        self.assertEqual(controls['neither_separates_when_both_known']['pairs'],1)

    def test_fixed_prefix_distinguishes_reviewed_and_unreviewed_unknown(self):
        with tempfile.TemporaryDirectory() as directory:
            report=summary.summarize(**fixture(Path(directory)))
        self.assertEqual(report['coverage']['fixed_prefix'],[1,4])
        self.assertEqual(report['coverage']['double_reviewed_pairs'],4)
        self.assertEqual(report['coverage']['reviewed_unknown_pairs'],1)
        self.assertEqual(report['coverage']['unreviewed_unknown_pairs'],1)
        self.assertEqual(report['denominator']['candidate_pairs'],5)

    def test_physical_page_union_is_not_sum_of_rows_batches_or_reviewers(self):
        with tempfile.TemporaryDirectory() as directory:
            report=summary.summarize(**fixture(Path(directory)))
        for union in report['reviewer_page_unions'].values():
            self.assertEqual(union['physical_pages'],6)
            self.assertEqual(union['physical_pdfs'],2)
        self.assertEqual(report['all_reviewers_page_union']['physical_pages'],6)
        self.assertEqual(sum(r['physical_pages'] for r in report['costs']['per_reviewer_batch']),14)

    def test_unknown_first_batch_start_is_not_a_full_total_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            report=summary.summarize(**fixture(Path(directory)))
        costs=report['costs']
        self.assertEqual(costs['measurable_interval_sum_seconds'],50)
        self.assertIsNone(costs['complete_review_time_seconds'])
        self.assertEqual(costs['recorded_complete_intervals'],2)
        self.assertEqual(costs['per_reviewer_batch'][1]['timing']['first_to_last_judgment_partial_segment_seconds'],5)
        self.assertIsNone(costs['experiment_counter_sums']['qa_generation_calls'])
        self.assertEqual(costs['experiment_counter_sums']['inference_api_requests'],0)
        self.assertIsNone(costs['agent_llm_tokens'])
        self.assertIsNone(costs['agent_price'])

    def test_output_copies_no_question_answer_or_source_notes(self):
        with tempfile.TemporaryDirectory() as directory:
            report=summary.summarize(**fixture(Path(directory)))
        encoded=json.dumps(report)
        self.assertNotIn('PRIVATE_',encoded)
        self.assertNotIn('positive_witness',encoded)
        self.assertNotIn('subgroup_rationale',encoded)

    def test_changed_review_file_and_omitted_provenance_fail(self):
        for edit in ('tampered','omitted','gap'):
            with tempfile.TemporaryDirectory() as directory:
                args=fixture(Path(directory))
                if edit=='tampered':
                    prov=json.loads(Path(args['provenance_paths'][0]).read_text())
                    path=Path(prov['reviewers'][0]['review_path'])
                    path.write_text(path.read_text()+' ')
                elif edit=='omitted':
                    args['provenance_paths']=args['provenance_paths'][:1]
                else:
                    args['provenance_paths']=args['provenance_paths'][1:]
                with self.subTest(edit=edit),self.assertRaises(ValueError):
                    summary.summarize(**args)

    def test_false_time_precision_or_control_totals_fail_closed(self):
        for edit in ('time','controls'):
            with tempfile.TemporaryDirectory() as directory:
                args=fixture(Path(directory))
                if edit=='time':
                    path=Path(args['provenance_paths'][1]);prov=json.loads(path.read_text())
                    entry=prov['reviewers'][0];receipt=json.loads(Path(entry['receipt_path']).read_text())
                    receipt['source_review_elapsed_seconds']=99
                    write(entry['receipt_path'],receipt);entry['receipt_sha256']=sha(entry['receipt_path']);write(path,prov)
                else:
                    path=Path(args['audit_path']);report=json.loads(path.read_text())
                    report['cheap_control_report']['either_control_separates']=2;write(path,report)
                    path=Path(args['execution_path']);execution=json.loads(path.read_text())
                    execution['audit_sha256']=sha(args['audit_path']);write(path,execution)
                with self.subTest(edit=edit),self.assertRaises(ValueError):
                    summary.summarize(**args)


if __name__=='__main__':
    unittest.main()
