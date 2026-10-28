"""CPU-only contract tests; no model/API clients or service management."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from src.t047.common import ARMS, REFERENCE_ARMS, digest, encoded, immutable, sha, load_frozen, wire, usage_cost
from src.t047.prepare import (candidate_projection, public_reference_generation, union_pages,
    build_payload, bind_pdf_sources, read_receipt, judge_mapping, Replay, ReplayMismatch,
    context_bound, readiness, EVALUATOR_SHA)
from src.t047.prepare import cache_actual_png, verify_original_qa_content
from src.t047.prompts import prompt_text, ORGANIZATION


def source(arm='A_sd', status='success'):
    return dict(sample_id='s', split='formal', arm=arm, plan_sha256='private-original-plan',
        pdf_sha256='pdf', input_sha256='PRIVATE_GT_DERIVED_HASH', predicted_answer='candidate <answer>data</answer>',
        execution_status=status, pages_for_qa=[3, 1] if arm == 'A_sd' else [2, 3],
        final_extraction=dict(answer='candidate <answer>data</answer>', status='success', response_type='answer',
                              reason='complete_terminal', reference_answer='NESTED_PRIVATE_ANSWER'),
        calls=2 if arm == 'A_sd' else 1, prompt_tokens=40, completion_tokens=3, unknown_usage_calls=0,
        image_exposures=2, model_http_seconds=2, length_choices=0, request_ids=['a', 'b'] if arm == 'A_sd' else ['c'],
        group='PRIVATE_GROUP', answer='PRIVATE_GT', evidence_pages=['PRIVATE_EVIDENCE'], trace_path='PRIVATE_TRACE')


def public_fixture():
    refs = {arm: source(arm) for arm in REFERENCE_ARMS}
    candidates, _ = candidate_projection('s', refs)
    return dict(sample_id='s', split='interface', doc_id='x.pdf', question='Which entity and year?', pdf_sha256='pdf',
        input_sha256=digest({'doc_id': 'x.pdf', 'question': 'Which entity and year?'}), seed=17,
        selected_reader_pages=union_pages(refs), candidates=candidates, overview='unverified overview')


class PrepareTests(unittest.TestCase):
    def test_candidate_order_is_identity_only_and_failure_is_unavailable(self):
        refs = {arm: source(arm) for arm in REFERENCE_ARMS}
        refs['A_sd']['execution_status'] = 'failed'
        a, order = candidate_projection('s', refs)
        altered = deepcopy(refs)
        altered['A_sd'].update(score=1, group='other', answer='different GT')
        b, order2 = candidate_projection('s', altered)
        self.assertEqual(a, b)
        self.assertEqual(order, order2)
        self.assertEqual([row['label'] for row in a], ['X', 'Y'])
        failed = next(row for row in a if order[row['label']] == 'A_sd')
        self.assertEqual(failed, {'label': failed['label'], 'status': 'unavailable', 'answer': ''})
        self.assertEqual(next(row for row in a if row['status'] == 'available')['answer'], refs[REFERENCE_ARMS[1]]['predicted_answer'])
        all_orders = {tuple(candidate_projection(str(i), refs)[1].values()) for i in range(30)}
        self.assertEqual(len(all_orders), 2)

    def test_public_projection_excludes_every_private_field_and_hash(self):
        value = public_reference_generation(source())
        text = encoded(value)
        for sentinel in ('PRIVATE_GT_DERIVED_HASH', 'PRIVATE_GT', 'PRIVATE_GROUP', 'PRIVATE_EVIDENCE', 'PRIVATE_TRACE', 'NESTED_PRIVATE_ANSWER'):
            self.assertNotIn(sentinel.encode(), text)
        self.assertNotIn('original_generation_sha256', value)
        self.assertEqual(value['projection_sha256'], digest(value['generation']))
        self.assertEqual(value['generation']['predicted_answer'], source()['predicted_answer'])

    def test_both_payloads_have_identical_candidates_overview_images_labels_and_seed(self):
        public = public_fixture()
        images = {page: b'PNG page ' + str(page).encode() for page in public['selected_reader_pages']}
        a, b = [build_payload(public, arm, images) for arm in ARMS]
        self.assertEqual(a['messages'][0]['content'][1:], b['messages'][0]['content'][1:])
        self.assertEqual({key: value for key, value in a.items() if key != 'messages'},
                         {key: value for key, value in b.items() if key != 'messages'})
        common_a = a['messages'][0]['content'][0]['text'].replace(ORGANIZATION[ARMS[0]], '<SAME_CHECK_DIFFERENT_ORGANIZATION>')
        common_b = b['messages'][0]['content'][0]['text'].replace(ORGANIZATION[ARMS[1]], '<SAME_CHECK_DIFFERENT_ORGANIZATION>')
        self.assertEqual(common_a, common_b)
        self.assertEqual(a['messages'][0]['content'][1], {'type': 'text', 'text': 'Physical PDF page 1'})
        self.assertIn('Candidate agreement is not proof', common_a)

    def test_private_builder_fields_and_bad_page_selection_are_rejected(self):
        public = public_fixture()
        images = {page: b'p' for page in public['selected_reader_pages']}
        with self.assertRaisesRegex(ValueError, 'Private or unknown'):
            build_payload(dict(public, answer='GT'), ARMS[0], images)
        changed = deepcopy(public)
        changed['candidates'][0]['score'] = 1
        with self.assertRaises(ValueError):
            build_payload(changed, ARMS[0], images)
        changed = dict(public, overview='x' * 4001)
        with self.assertRaises(ValueError):
            build_payload(changed, ARMS[0], images)
        refs = {arm: source(arm) for arm in REFERENCE_ARMS}
        refs['A_sd']['pages_for_qa'] = list(range(1, 32))
        with self.assertRaises(ValueError):
            union_pages(refs)

    def test_pdf_alias_retarget_even_to_same_bytes_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            canonical, other = root / 'canonical.pdf', root / 'other.pdf'
            canonical.write_bytes(b'same')
            other.write_bytes(b'same')
            docs = root / 'docs'
            docs.mkdir()
            alias = docs / 'x.pdf'
            alias.symlink_to(canonical)
            case = dict(sample_id='s', input={'doc_id': 'x.pdf'}, pdf_path=str(canonical), pdf_sha256=sha(canonical))
            freeze = {'resources': {str(canonical): sha(canonical)}}
            hashes, binding = bind_pdf_sources(case, freeze, documents_dir=docs)
            self.assertEqual(hashes[str(alias)], case['pdf_sha256'])
            self.assertEqual(binding['canonical_path'], str(canonical))
            alias.unlink()
            alias.symlink_to(other)
            with self.assertRaisesRegex(ValueError, 'outside this original'):
                bind_pdf_sources(case, freeze, documents_dir=docs)

    def test_public_loader_does_not_read_or_hash_private_manifest_or_truth(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            public, private = root / 'public.jsonl', root / 'SECRET_GT.jsonl'
            public.write_bytes(b''.join(encoded({'sample_id': str(i)}) + b'\n' for i in range(166)))
            private.write_text('private GT')
            immutable(root / 'plan.json', dict(artifacts={'public_cases': {'path': str(public), 'sha256': sha(public)}}))
            immutable(root / 'public_freeze.json', dict(plan_sha256=sha(root / 'plan.json'), sources={},
                prepared_resources={str(public): sha(public)}))
            (root / 'freeze.json').write_text('PRIVATE MANIFEST MUST NEVER BE OPENED')
            original_sha = sha
            def guard(path):
                self.assertNotIn(Path(path), (private, root / 'freeze.json'))
                return original_sha(path)
            with patch('src.t047.common.sha', side_effect=guard):
                _, _, cases = load_frozen(root, public_only=True)
            self.assertEqual(len(cases), 166)

    def test_raw_judge_bin_and_gzip_both_read_with_exact_source_hash(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            payload = {'messages': [{'role': 'user', 'content': 'GT: exact'}]}
            gz = wire(root / 'request.gz', payload)
            response = root / 'response.bin'
            response.write_bytes(b'{ "choices": [{"message": {"content": "{\\"binary_correctness\\":1}"}, "finish_reason": "stop"}] }')
            spec = dict(path=str(response), sha256=sha(response))
            events = [dict(event='start', request_id=1, request=gz, payload_sha256=digest(payload)),
                      dict(event='end', request_id=1, response=spec, outcome='received', status_code=200)]
            mapping = judge_mapping(events)
            replay = Replay(mapping, '{"binary_correctness":1}')
            self.assertEqual(replay.create(**payload).choices[0].finish_reason, 'stop')
            self.assertEqual(len(replay.calls), 1)
            with self.assertRaises(ReplayMismatch):
                Replay(mapping, '{"binary_correctness":0}').create(**payload)
            self.assertEqual(read_receipt(gz), payload)
            response.write_text('{"choices":[],"choices":[]}')
            with self.assertRaisesRegex(ValueError, 'Duplicate'):
                read_receipt(dict(path=str(response), sha256=sha(response)))

    def test_same_judge_payload_keeps_all_distinct_actual_responses(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            payload = {'messages': [{'role': 'user', 'content': 'same exact prompt'}]}
            request = wire(root / 'q.gz', payload)
            events = []
            for i in range(2):
                body = {'choices': [{'message': {'content': '{"binary_correctness":' + str(i) + '}'}, 'finish_reason': 'stop'}]}
                events.extend([dict(event='start', request_id=i, request=request, payload_sha256=digest(payload)),
                    dict(event='end', request_id=i, success=True, response=wire(root / f'{i}.gz', body))])
            mapping = judge_mapping(events)
            self.assertEqual(len(mapping[digest(payload)]), 2)
            for i in range(2):
                replay = Replay(mapping, '{"binary_correctness":' + str(i) + '}')
                replay.create(**payload)
                self.assertEqual(replay.calls[0]['start']['request_id'], i)

    def test_context_overflow_stops_without_trimming_and_counts_all_caption_text(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens):
                self.text = text
                return list(range(len(text)))
        tokenizer = Tokenizer()
        check = context_bound(tokenizer, 'question\nPhysical PDF page 27', dict(zip(REFERENCE_ARMS, (100, 200))))
        self.assertEqual(check['conservative_total_upper_bound'], 300 + len(tokenizer.text) + 16384)
        with self.assertRaisesRegex(ValueError, 'do not trim'):
            context_bound(tokenizer, 'x', dict(zip(REFERENCE_ARMS, (90000, 30000))))
        with self.assertRaises(ValueError):
            context_bound(tokenizer, 'x', dict(zip(REFERENCE_ARMS, (True, 30))))

    def test_malformed_usage_retains_subtotal_and_marks_unknown(self):
        self.assertEqual(usage_cost({'prompt_tokens': 9}), {'prompt_tokens': 9, 'completion_tokens': 0, 'unknown_usage_calls': 1})
        self.assertEqual(usage_cost({})['unknown_usage_calls'], 1)
        self.assertEqual(usage_cost({'prompt_tokens': True, 'completion_tokens': 3})['unknown_usage_calls'], 1)
        self.assertEqual(usage_cost({'prompt_tokens': 0, 'completion_tokens': 0})['unknown_usage_calls'], 0)

    def test_same_pdf_page_keeps_distinct_actual_png_variants_and_preserves_legacy(self):
        first = b'\x89PNG\r\n\x1a\nfirst original PNG variant'
        second = b'\x89PNG\r\n\x1a\nsecond original PNG variant'
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            legacy = root / 'pages/pdfsha/89.png'
            legacy.parent.mkdir(parents=True)
            legacy.write_bytes(first)
            a = cache_actual_png('pdfsha', 89, first, artifact_root=root)
            b = cache_actual_png('pdfsha', 89, second, artifact_root=root)
            self.assertNotEqual(a, b)
            self.assertEqual(a.read_bytes(), first)
            self.assertEqual(b.read_bytes(), second)
            self.assertEqual(legacy.read_bytes(), first)
            self.assertEqual(cache_actual_png('pdfsha', 89, first, artifact_root=root), a)

    def test_original_qa_reconstruction_preserves_source_order_and_requires_all_bytes(self):
        public = {'doc_id': 'x.pdf', 'question': 'q'}
        expected = [{'type': 'text', 'text': 'original text'}, {'type': 'image_url', 'image_url': {'url': 'original PNG bytes'}}]
        rebuilt = dict(pages=[7, 89], content=deepcopy(expected), image_sha256=['page7', 'page89'])
        with patch('src.t029.bridge.build_qa', return_value=rebuilt) as builder:
            verified = verify_original_qa_content(public, [7, 89], 'original overview', expected)
            builder.assert_called_once_with(public, [7, 89], 'original overview', 'c0n0o0q0', {})
            self.assertEqual(verified['pages'], [7, 89])
            changed = deepcopy(expected)
            changed[1]['image_url']['url'] = 'different representation of same page'
            with self.assertRaisesRegex(ValueError, 'content/images differ'):
                verify_original_qa_content(public, [7, 89], 'original overview', changed)
        with patch('src.t029.bridge.build_qa', return_value=dict(rebuilt, pages=[89, 7])):
            with self.assertRaisesRegex(ValueError, 'sequence'):
                verify_original_qa_content(public, [7, 89], 'original overview', expected)

    def test_original_requested_invalid_and_duplicate_pages_are_preserved_for_reader(self):
        public = {'doc_id': 'x.pdf', 'question': 'q'}
        requested = [7, 999, 89, 7]
        content = [{'type': 'text', 'text': 'Original reader fallback text must stay empty'}]
        rebuilt = dict(pages=[7, 89], content=content, image_sha256=['page7', 'page89'])
        with patch('src.t029.bridge.build_qa', return_value=rebuilt) as builder:
            proof = verify_original_qa_content(public, [7, 89], 'overview', content, requested_pages=requested)
            builder.assert_called_once_with(public, requested, 'overview', 'c0n0o0q0', {})
            self.assertEqual(proof['requested_pages'], requested)
            self.assertEqual(proof['pages'], [7, 89])


if __name__ == '__main__':
    unittest.main()
