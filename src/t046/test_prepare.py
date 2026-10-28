"""No API tests: source rules, full-wire equivalence, and settled reference gate."""
from copy import deepcopy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from src.t046.common import digest, wire, read_wire, encoded, sha, save, load_frozen
from src.t046.prepare import (select_pages, readiness, Replay, ReplayMismatch, EVALUATOR_SHA,
                             public_reference_generation, bind_pdf_sources)


def ranking(zero=True):
    # Visual ranking favors later pages; physical ties should never replace it.
    pages = [dict(page_1based=p, bm25_score=0.0, colqwen_score=float(p // 2)) for p in range(1, 11)]
    if not zero:
        pages[9]['bm25_score'] = 1e-300
    visual = [10, 8, 9, 6, 7, 4, 5, 2, 3, 1]
    return dict(pages=pages, colqwen_ranked_pages=visual, page_budget=8,
                selected_ranked_pages=list(range(1, 9)), selected_reader_pages=list(range(1, 9)))


def fixture():
    case = dict(sample_id='s', split='formal', pdf_sha256='pdf', input={'doc_id': 'x', 'question': 'q', 'answer': 'GT'})
    result = dict(sample_id='s', split='formal', pdf_sha256='pdf', input_sha256=digest(case['input']),
                  arm='C_hybrid', plan_sha256='p', predicted_answer='a')
    label = dict(sample_id='s', split='formal', pdf_sha256='pdf', arm='C_hybrid', plan_sha256='p',
        predicted_answer='a', generation_fingerprint=digest(dict(result=result,input=case['input'],pdf_sha256='pdf')),
        unresolved_judge=False, score=1, evaluator_sha256=EVALUATOR_SHA, judge_model='gpt-6-luna',
        judge_max_tokens=512, judge_temperature=0, add_notanswerable=True)
    return case, result, label


class PrepareTests(unittest.TestCase):
    def test_pdf_alias_exact_case_target_is_bound_under_both_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); documents = root / 'reader'; documents.mkdir()
            target = root / 'original.pdf'; target.write_bytes(b'original PDF bytes')
            alias = documents / 'document.pdf'; alias.symlink_to(target)
            case = dict(sample_id='s', input={'doc_id': alias.name}, pdf_path=str(target), pdf_sha256=sha(target))
            freeze = {'resources': {str(target): sha(target)}}
            original_freeze = deepcopy(freeze)
            hashes, binding = bind_pdf_sources(case, freeze, documents_dir=documents)
            self.assertEqual(hashes, {str(target): case['pdf_sha256'], str(alias): case['pdf_sha256']})
            self.assertEqual(binding['reference_resource_key'], case['pdf_path'])
            self.assertEqual(binding['resolved_path'], str(target))
            self.assertEqual(freeze, original_freeze)

    def test_pdf_alias_other_target_rejected_even_with_identical_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); target = root / 'original.pdf'; other = root / 'other.pdf'
            target.write_bytes(b'identical'); other.write_bytes(b'identical')
            alias = root / 'document.pdf'; alias.symlink_to(other)
            case = dict(sample_id='s', input={'doc_id': alias.name}, pdf_path=str(target), pdf_sha256=sha(target))
            with self.assertRaisesRegex(ValueError, 'outside this case'):
                bind_pdf_sources(case, {'resources': {str(target): sha(target)}}, documents_dir=root)

    def test_pdf_original_target_sha_drift_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); target = root / 'original.pdf'; target.write_bytes(b'original')
            alias = root / 'document.pdf'; alias.symlink_to(target)
            case = dict(sample_id='s', input={'doc_id': alias.name}, pdf_path=str(target), pdf_sha256=sha(target))
            freeze = {'resources': {str(target): sha(target)}}
            target.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'canonical PDF bytes changed'):
                bind_pdf_sources(case, freeze, documents_dir=root)

    def test_pdf_dangling_alias_or_missing_original_manifest_key_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); target = root / 'original.pdf'; target.write_bytes(b'original')
            alias = root / 'document.pdf'; alias.symlink_to(root / 'missing.pdf')
            case = dict(sample_id='s', input={'doc_id': alias.name}, pdf_path=str(target), pdf_sha256=sha(target))
            with self.assertRaises(FileNotFoundError):
                bind_pdf_sources(case, {'resources': {str(target): sha(target)}}, documents_dir=root)
            alias.unlink(); alias.symlink_to(target)
            with self.assertRaisesRegex(ValueError, 'canonical PDF resource SHA'):
                bind_pdf_sources(case, {'resources': {str(alias): sha(target)}}, documents_dir=root)

    def test_frozen_loader_rejects_alias_retarget_even_when_hash_is_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); target = root / 'original.pdf'; other = root / 'other.pdf'
            target.write_bytes(b'identical'); other.write_bytes(b'identical')
            alias = root / 'document.pdf'; alias.symlink_to(target)
            case = dict(sample_id='s', input={'doc_id': alias.name}, pdf_path=str(target), pdf_sha256=sha(target))
            hashes, binding = bind_pdf_sources(case, {'resources': {str(target): sha(target)}}, documents_dir=root)
            public = root / 'public.jsonl'
            public.write_bytes(b''.join(encoded({'sample_id': str(i)}) + b'\n' for i in range(166)))
            save(root / 'plan.json', {'artifacts': {'public_cases': {'path': str(public), 'sha256': sha(public)}},
                                     'resolved_pdf_bindings': [binding]})
            save(root / 'freeze.json', {'plan_sha256': sha(root / 'plan.json'), 'sources': {},
                                       'prepared_resources': dict(hashes, **{str(public): sha(public)})})
            self.assertEqual(len(load_frozen(root, public_only=True)[2]), 166)
            alias.unlink(); alias.symlink_to(other)
            self.assertEqual(sha(alias), case['pdf_sha256'])
            with self.assertRaisesRegex(ValueError, 'alias/canonical binding changed'):
                load_frozen(root, public_only=True)

    def test_strict_zero_and_visual_ties_physical_reader_order(self):
        got = select_pages(ranking())
        self.assertTrue(got['bm25_all_zero'])
        self.assertEqual(got['selected_reader_pages'], [2, 4, 5, 6, 7, 8, 9, 10])
        self.assertFalse(got['reuse_generation'])
        # Arbitrarily small positive score is not zero and must preserve C.
        unchanged = select_pages(ranking(False))
        self.assertEqual(unchanged['selected_reader_pages'], list(range(1, 9)))
        self.assertTrue(unchanged['reuse_generation'])

    def test_nonfinite_or_incomplete_source_refused(self):
        malformed = ranking(); malformed['pages'][0]['bm25_score'] = float('nan')
        with self.assertRaises(ValueError): select_pages(malformed)
        malformed = ranking(); malformed['pages'][0]['page_1based'] = 2
        with self.assertRaises(ValueError): select_pages(malformed)

    def test_missing_and_unresolved_labels_remain_not_ready(self):
        case, result, label = fixture()
        status, _, _ = readiness([case], [result], [], 'p')
        self.assertEqual(status['status'], 'NOT_READY')
        self.assertEqual(status['model_api_calls'], 0)
        bad = dict(label, unresolved_judge=True)
        self.assertEqual(readiness([case], [result], [bad], 'p')[0]['status'], 'NOT_READY')
        self.assertEqual(readiness([case], [result], [label], 'p')[0]['status'], 'READY_FOR_CPU_FREEZE')

    def test_wrong_gt_fingerprint_bool_or_duplicate_refused(self):
        case, result, label = fixture()
        altered = deepcopy(case); altered['input']['answer'] = 'other'
        with self.assertRaises(ValueError): readiness([altered], [result], [label], 'p')
        with self.assertRaises(ValueError): readiness([case], [result], [dict(label, score=True)], 'p')
        with self.assertRaises(ValueError): readiness([case], [result], [label, label], 'p')

    def test_payload_seed_and_field_presence_are_real_identity(self):
        original = dict(seed=7, messages=[{'role': 'user', 'content': 'image bytes here'}])
        with tempfile.TemporaryDirectory() as tmp:
            spec = wire(Path(tmp) / 'payload.gz', original)
            self.assertEqual(read_wire(spec), original)
            self.assertNotEqual(digest(original), digest(dict(original, seed=8)))
            self.assertNotEqual(digest(original), digest(dict(original, n=1)))
            Path(spec['path']).write_bytes(b'corrupted')
            with self.assertRaises(ValueError): read_wire(spec)

    def test_judge_replay_cannot_accept_wrong_gt_payload(self):
        expected = {'messages': [{'role': 'user', 'content': 'GT:5'}]}
        body = {'choices': [{'message': {'content': '{"binary_correctness":1}'}, 'finish_reason': 'stop'}]}
        replay = Replay(expected, body)
        with self.assertRaises(ReplayMismatch):
            replay.create(messages=[{'role': 'user', 'content': 'GT:6'}])
        self.assertEqual(replay.calls, 0)
        self.assertEqual(replay.create(**expected).choices[0].finish_reason, 'stop')

    def test_generation_freeze_loader_does_not_open_private_truth(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); public = root / 'public.jsonl'; private = root / 'truth.jsonl'
            public.write_bytes(b''.join(encoded({'sample_id': str(i)}) + b'\n' for i in range(166)))
            private.write_text('private GT which generation must not even hash\n')
            plan = {'artifacts': {'public_cases': {'path': str(public), 'sha256': sha(public)},
                                  'truth_cases': {'path': str(private), 'sha256': sha(private)}}}
            save(root / 'plan.json', plan)
            save(root / 'freeze.json', {'plan_sha256': sha(root / 'plan.json'), 'sources': {},
                'prepared_resources': {str(public): sha(public), str(private): sha(private)},
                'private_resource_paths': [str(private)]})
            original_sha = sha
            def guarded(path):
                self.assertNotEqual(Path(path), private, 'Generation read a private GT file')
                return original_sha(path)
            with patch('src.t046.common.sha', side_effect=guarded):
                self.assertEqual(len(load_frozen(root, public_only=True)[2]), 166)

    def test_public_reference_excludes_gt_sentinels_but_binds_full_original(self):
        original = dict(sample_id='s', split='formal', arm='C_hybrid', plan_sha256='p',
            pdf_sha256='pdf', input_sha256='opaque', predicted_answer='model answer',
            execution_status='success', pages_for_qa=[1], calls=1, prompt_tokens=100,
            completion_tokens=7, unknown_usage_calls=0, image_exposures=1,
            model_http_seconds=2, length_choices=0, request_ids=['r'],
            final_extraction=dict(answer='model answer', status='success',
                                  reference_answer='NESTED_PRIVATE_ANSWER_SENTINEL'),
            group='PRIVATE_GROUP_SENTINEL', answer='PRIVATE_ANSWER_SENTINEL',
            evidence_pages=['PRIVATE_EVIDENCE_SENTINEL'],
            future_private={'other': 'FUTURE_PRIVATE_SENTINEL'})
        provenance = dict(original_plan_sha256='p', original_generation_sha256=digest(original),
                          request={'path': 'public request'}, trace_path='PRIVATE_TRACE_SENTINEL',
                          original_judgment_sha256='opaque-private-judgment')
        public = public_reference_generation(original, provenance, 'payload')
        serialized = encoded(public)
        for sentinel in ('PRIVATE_GROUP_SENTINEL', 'PRIVATE_ANSWER_SENTINEL', 'PRIVATE_EVIDENCE_SENTINEL',
                         'NESTED_PRIVATE_ANSWER_SENTINEL', 'FUTURE_PRIVATE_SENTINEL', 'PRIVATE_TRACE_SENTINEL'):
            self.assertNotIn(sentinel.encode(), serialized)
        self.assertEqual(public['generation']['predicted_answer'], 'model answer')
        self.assertEqual(public['original_generation_sha256'], digest(original))
        self.assertEqual(public['projection_sha256'], digest(public['generation']))
        self.assertNotEqual(public['original_generation_sha256'], public['projection_sha256'])
        self.assertEqual(original['group'], 'PRIVATE_GROUP_SENTINEL')  # private snapshot unchanged
        with self.assertRaises(ValueError):
            public_reference_generation(original, dict(provenance, original_generation_sha256=digest(public['generation'])), 'payload')

if __name__ == '__main__': unittest.main()
