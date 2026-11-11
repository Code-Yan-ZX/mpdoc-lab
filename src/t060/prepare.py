"""Deterministic, score-blind public/private cohort preparation and source freeze."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

from .common import ART, MODEL, OUT, PLAN, PYTHON, ROOT, append, digest, rows, save, sha

SEED = 20261111060
ARM_GROUPS = {
    'i1': ['i1_same', 'i1_reorder', 'i1_diverse'],
    'i2': ['i2_relevance', 'i2_discriminate'],
    'i3': ['i3_bbox', 'i3_relation'],
    'i4': ['i4_early', 'i4_uniform', 'i4_marginal'],
    'i6': ['i6_append', 'i6_revoke', 'i6_fresh'],
    'i7': ['i7_unit', 'i7_dedup', 'i7_noise'],
    'i8': ['i8_top', 'i8_random', 'i8_audit'],
}
PAIRS = [('i1_diverse', 'i1_same'), ('i1_diverse', 'i1_reorder'),
         ('i2_discriminate', 'i2_relevance'), ('i3_relation', 'i3_bbox'),
         ('i4_marginal', 'i4_early'), ('i4_marginal', 'i4_uniform'),
         ('i5_equivariance', 'i5_answer'), ('i5_answer', 'i5_base'),
         ('i6_revoke', 'i6_append'), ('i6_revoke', 'i6_fresh'),
         ('i7_noise', 'i7_unit'), ('i7_noise', 'i7_dedup'),
         ('i8_audit', 'i8_top'), ('i8_audit', 'i8_random')]


def order(value):
    return hashlib.sha256(f'{SEED}:{value}'.encode()).hexdigest()


def question_group(question):
    q = question.casefold()
    if re.search(r'\b(how many|list all|total number|all the|which .+ (?:have|are)|not .*(?:found|present))\b', q):
        return 'set'
    if re.search(r'\b(ratio|difference|percent|percentage|average|amount|sum|revenue|income|rate|higher|lower|increase|decrease|how much|value)\b', q):
        return 'numeric'
    return 'general'


def prepare():
    import fitz
    if PLAN.exists():
        raise FileExistsError('An immutable plan already exists; use the saved cohort')
    public = ART / 'public_cases.jsonl'
    truth_path = ART / 'private/truth.jsonl'
    calibration_path = ART / 'private/calibration.jsonl'
    if public.exists() or truth_path.exists():
        raise FileExistsError('Prepared cohort already exists; inspect rather than overwrite')
    samples_path = ROOT / 'data/MMLongBench/samples.json'
    candidates_path = ROOT / 'research/results/T029/official_actual_candidates.json'
    samples = json.loads(samples_path.read_text())
    candidates = json.loads(candidates_path.read_text())['entries']
    candidate_lookup = {(v['doc_id'], v['question']): v['top_pages'] for v in candidates.values()}
    grouped = defaultdict(list)
    for index, sample in enumerate(samples):
        grouped[sample['doc_id']].append((index, sample))
    selected = []
    for doc_id in sorted(grouped, key=order):
        desired = ('numeric', 'set', 'general')[int(order(doc_id)[:8], 16) % 3]
        eligible = [x for x in grouped[doc_id] if question_group(x[1]['question']) == desired]
        index, sample = min(eligible or grouped[doc_id], key=lambda x: order(x[1]['question']))
        selected.append((index, sample))
    if len(selected) < 90:
        raise ValueError('Fewer than 90 distinct documents available')
    counts = [('smoke', 2), ('train', 32), ('calibration', 16), ('formal', 40)]
    assignments = [name for name, count in counts for _ in range(count)]
    manifest = {str(samples_path.resolve()): sha(samples_path), str(candidates_path): sha(candidates_path)}
    summary_inventory = []
    for (index, sample), split in zip(selected, assignments):
        doc_id = sample['doc_id']
        pdf = (ROOT / 'data/MMLongBench/documents' / doc_id).resolve(strict=True)
        summary = Path('/home/yzx/doct/artifacts/mmlb/qwen35_9b/summaries') / (doc_id + '.json')
        data = json.loads(summary.read_text())
        with fitz.open(pdf) as document:
            n_pages = len(document)
        ranked = list(dict.fromkeys(int(p) for p in candidate_lookup[(doc_id, sample['question'])]))
        if not ranked or any(p < 1 or p > n_pages for p in ranked):
            raise ValueError('Invalid frozen candidate physical page: ' + doc_id)
        summaries = {str(page): str(data.get('pages', {}).get(str(page), {}).get('summary', ''))
                     for page in range(1, n_pages + 1)}
        pdf_hash = sha(pdf)
        case = dict(sample_id=f'mmlb-{index:04d}', doc_id=doc_id, question=sample['question'],
                    pdf_path=str(pdf), pdf_sha256=pdf_hash, n_pages=n_pages,
                    candidate_pages=ranked[:30], summaries=summaries, split=split,
                    question_group=question_group(sample['question']))
        append(public, case)
        private = dict(sample_id=case['sample_id'], split=split, pdf_sha256=pdf_hash, input=sample)
        append(truth_path, private)
        if split == 'calibration':
            append(calibration_path, private)
        manifest[str(pdf)] = pdf_hash
        manifest[str(summary)] = sha(summary)
        summary_inventory.append(dict(sample_id=case['sample_id'], split=split,
                                      question_group=case['question_group'], n_pages=n_pages,
                                      pdf_sha256=pdf_hash, input_sha256=digest(case)))
    manifest[str(public)] = sha(public)
    save(OUT / 'selection.json', dict(seed=SEED, split_counts=dict(counts),
         selection='PDF hash ordering, one question per PDF chosen by question-only stratum and hash; no outcome filtering',
         historic_exposure=True, inputs=summary_inventory, public_cases_path=str(public),
         public_manifest=manifest,
         private_manifest={str(truth_path): sha(truth_path), str(calibration_path): sha(calibration_path)},
         question_groups=dict(Counter(x['question_group'] for x in summary_inventory if x['split'] == 'formal'))))
    print(json.dumps({'prepared': len(summary_inventory), 'counts': dict(counts),
                      'formal_groups': dict(Counter(x['question_group'] for x in summary_inventory if x['split'] == 'formal'))}))


def freeze():
    if PLAN.exists():
        raise FileExistsError('Plan already frozen')
    selection = json.loads((OUT / 'selection.json').read_text())
    source_files = sorted((ROOT / 'src/t060').glob('*.py')) + [ROOT / 'scripts/t060_launch.sh',
                    ROOT / 'research/protocols/T060_eight_ideas_batch.md', OUT / 'selection.json']
    required = {'inference.py', 'navigation.py', 'vision.py', 'train_equivariance.py',
                'client.py', 'runtime.py', 'controller.py', 'study.py', 'judge.py', 'analyze.py'}
    if not required <= {p.name for p in source_files}:
        raise ValueError('Implementation incomplete before freeze: ' + str(required - {p.name for p in source_files}))
    manifest = dict(selection['public_manifest'])
    for path in source_files:
        manifest[str(path)] = sha(path)
    # Training data and CPU-trained selector must already exist before freezing.
    for path in sorted((ART / 'vision').glob('*.json*')):
        manifest[str(path)] = sha(path)
    for path in sorted((ART / 'vision/selectors').glob('*.json')):
        manifest[str(path)] = sha(path)
    if not any('selector' in Path(path).name for path in manifest):
        raise ValueError('Missing trained relation selector artifact')
    now = time.time()
    plan = dict(experiment='T060', schema=1, seed=SEED, created_unix=now,
                deadline_unix=now + 18 * 3600, judge_deadline_unix=now + 18 * 3600,
                public_cases_path=selection['public_cases_path'], truth_path=str(ART / 'private/truth.jsonl'),
                calibration_truth_path=str(ART / 'private/calibration.jsonl'),
                manifest=manifest, private_manifest=selection['private_manifest'],
                groups=ARM_GROUPS, pairs=PAIRS, arms=['b_direct'] + [a for group in ARM_GROUPS.values() for a in group],
                training_arms=['i5_base', 'i5_answer', 'i5_equivariance'],
                limits=dict(generation_http=8000, judge_http=3000, max_tokens=2048,
                            max_images=5, image_long_edge=1024, workers=4,
                            calls_per_arm_case=6, training_seconds=6*3600),
                endpoint='http://127.0.0.1:8060/v1', model_alias='docmemo-model',
                max_judge_requests=3000, service_seconds=8*3600, startup_seconds=3600,
                services={'reader': dict(gpu=1,port=8060,model_alias='docmemo-model',model_path=MODEL,
                    python=PYTHON,max_model_len=65536,memory=.60,max_num_seqs=4,
                    max_num_batched_tokens=4096,max_images=16,cuda_home='/usr/local/cuda-12.9',
                    dependencies_path='/home/yzx/doct/artifacts/T057/extractor_deps',
                    flashinfer_workspace_base=str(ART / 'compiler'),
                    verification_path='/home/yzx/doct/artifacts/T057/reader_verification.json')},
                evaluation={'model':'gpt-6-luna','add_notanswerable':True,
                            'evaluator_sha256':sha(ROOT / 'evaluation/evaluate_responses.py')},
                historic_exposure=True,
                comparison_scope='controlled exploratory prototypes; no external SOTA claim')
    save(PLAN, plan)
    print(json.dumps({'frozen':str(PLAN),'sha256':sha(PLAN),'formal':40,'arms':len(plan['arms'])+3}))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','freeze'])
    args=parser.parse_args()
    (prepare if args.action=='prepare' else freeze)()


if __name__=='__main__':
    main()
