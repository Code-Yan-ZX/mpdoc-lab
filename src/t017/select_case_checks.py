"""Select up to ten formal T017 cases for original-PDF fact-chain inspection.

This helper never judges answers or changes experiment outputs. Selection uses
only existing gpt-6-luna labels, preferring calculation/comparison questions and
then sample ID. Missing directions are explicitly recorded as ``none``. Run
only after formal transitions, increments, traces and all three judge files are
complete. Uncompressed traces or the verified gzip archive are accepted.

Example:
    python3 src/t017/select_case_checks.py
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RESULTS = ROOT / 'research/results/T017'
MAX_CASES = 10
CATEGORIES = ('C_repairs_A', 'C_breaks_A', 'C_beats_B', 'C_loses_to_B',
              'B_repairs_A', 'B_breaks_A')
POLICIES = {'B': 'generic', 'C': 'constraint'}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load_rows(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def unique_index(rows: Iterable[dict], key, label: str) -> dict:
    result = {}
    for row in rows:
        item = key(row)
        if item in result:
            raise ValueError(f'Duplicate {label}: {item}')
        result[item] = row
    return result


def identity(row: dict) -> tuple:
    sample = row.get('input', row)
    return sample['doc_id'], sample['question'], tuple(sorted(sample['evidence_pages']))


def category_members(row: dict) -> list[str]:
    """Describe transitions of existing official judge labels; never infer labels."""
    scores = row['correct']
    if set(scores) != {'A', 'B', 'C'} or any(v not in (0, 1) for v in scores.values()):
        raise ValueError('Transitions must contain completed binary A/B/C judge labels')
    a, b, c = (scores[arm] for arm in ('A', 'B', 'C'))
    flags = (a == 0 and c == 1, a == 1 and c == 0, b == 0 and c == 1, b == 1 and c == 0,
             a == 0 and b == 1, a == 1 and b == 0)
    return [category for category, active in zip(CATEGORIES, flags) if active]


def priority(row: dict) -> tuple:
    return row['question_type'] not in ('calculation', 'comparison'), row['sample_id']


def select_cases(transitions: list[dict]) -> tuple[list[str], dict]:
    """Cover each nonempty direction, aim for two each, then fill to ten.

    A single case may cover multiple directions. Six fixed category passes
    first prevent a large positive bucket from crowding out a negative bucket.
    The remaining slots use one globally ordered union of discordant samples.
    """
    ordered = sorted(transitions, key=priority)
    buckets = {category: [r['sample_id'] for r in ordered if category in category_members(r)]
               for category in CATEGORIES}
    chosen: list[str] = []
    for target_count in (1, 2):
        for category in CATEGORIES:
            covered = sum(sid in chosen for sid in buckets[category])
            if covered >= target_count:
                continue
            next_id = next((sid for sid in buckets[category] if sid not in chosen), None)
            if next_id is not None and len(chosen) < MAX_CASES:
                chosen.append(next_id)
    for row in ordered:
        sid = row['sample_id']
        if sid not in chosen and category_members(row) and len(chosen) < MAX_CASES:
            chosen.append(sid)
    coverage = {category: dict(status='available' if bucket else 'none', eligible_count=len(bucket),
        eligible_sample_ids=bucket, selected_sample_ids=[sid for sid in chosen if sid in bucket])
        for category, bucket in buckets.items()}
    return chosen, coverage


def read_selected_traces(directory: Path, selected: set[str], expected: set[str],
                         cohort_path: Path) -> tuple[dict, dict]:
    """Verify complete trace identity coverage, retaining only queued traces."""
    selected_traces, keys = {}, set()
    digest, size, count = hashlib.sha256(), 0, 0

    def consume(lines):
        nonlocal size, count
        for line in lines:
            if not line.strip():
                raise ValueError('Blank lines in trace input are not supported')
            digest.update(line)
            size += len(line)
            count += 1
            row = json.loads(line)
            key = row['sample_id'], row['policy']
            if key in keys:
                raise ValueError(f'Duplicate trace: {key}')
            keys.add(key)
            if row['sample_id'] in selected:
                selected_traces[key] = row

    path = directory / 'traces.jsonl'
    if path.exists():
        with path.open('rb') as handle:
            consume(handle)
        source = dict(format='jsonl', path=str(path), sha256=digest.hexdigest(), bytes=size, rows=count)
    else:
        archive_dir = directory / 'trace_archive'
        index_path = archive_dir / 'index.json'
        index = json.loads(index_path.read_text())
        if index.get('format') != 't017-traces-gzip-v1':
            raise ValueError('Unsupported trace archive format')
        if sha256(cohort_path) != index['cohort']['sha256']:
            raise ValueError('Trace archive cohort binding differs')
        chunks = []
        for number, chunk in enumerate(index['chunks']):
            if chunk['filename'] != f'part-{number:04d}.jsonl.gz':
                raise ValueError('Invalid archive chunk order/name')
            compressed = (archive_dir / chunk['filename']).read_bytes()
            if hashlib.sha256(compressed).hexdigest() != chunk['compressed_sha256']:
                raise ValueError('Compressed trace chunk hash differs')
            raw = gzip.decompress(compressed)
            if hashlib.sha256(raw).hexdigest() != chunk['raw_sha256'] or len(raw) != chunk['raw_bytes']:
                raise ValueError('Restored trace chunk differs')
            lines = raw.splitlines(keepends=True)
            if len(lines) != chunk['lines']:
                raise ValueError('Restored trace chunk line count differs')
            parsed_keys = [dict(sample_id=json.loads(line)['sample_id'], policy=json.loads(line)['policy']) for line in lines]
            if parsed_keys != chunk['sample_keys']:
                raise ValueError('Restored trace chunk sample keys differ')
            consume(lines)
            chunks.append(dict(filename=chunk['filename'], compressed_sha256=chunk['compressed_sha256']))
        if (digest.hexdigest() != index['source']['sha256'] or size != index['source']['bytes']
                or count != index['source']['lines']):
            raise ValueError('Joined trace archive differs from source binding')
        source = dict(format='t017-traces-gzip-v1', index_path=str(index_path), index_sha256=sha256(index_path),
                      sha256=digest.hexdigest(), bytes=size, rows=count, chunks=chunks)
    if keys != {(sid, policy) for sid in expected for policy in POLICIES.values()}:
        raise ValueError('Formal trace cohort is incomplete or contains extra rows')
    return selected_traces, source


def arm_observation(trace: dict, increments: dict, cohort: dict, arm: str) -> dict:
    rounds = []
    for index, step in enumerate(trace['rounds']):
        before = step['read_pages_before']
        after = step.get('read_pages_after', before)
        actual_new = sorted(set(after) - set(before))
        selected = step.get('selected_pages', [])
        if actual_new != sorted(selected):
            raise ValueError('Trace selected pages differ from its actual new-page set')
        increment = increments.get((trace['sample_id'], arm, step['round']))
        if actual_new:
            if increment is None or sorted(increment['new_pages']) != actual_new:
                raise ValueError('Page-increment output differs from the actual trace reading')
            consumer = (trace['rounds'][index+1]['grounding']
                        if index+1 < len(trace['rounds']) else trace['final_call'])
            if not set(actual_new).issubset(consumer['pages']):
                raise ValueError('Selected pages do not enter the next actual image call')
            if step['query'] != step['candidate_pool']['query']:
                raise ValueError('Trace query does not reach candidate retrieval')
            consumer_record = dict(stage=consumer['stage'], pages=consumer['pages'],
                image_mapping=consumer['image_mapping'], finish_reason=consumer['finish_reason'])
        else:
            if increment is not None:
                raise ValueError('Increment claims pages where trace has no added page')
            consumer_record = None
        rounds.append(dict(round=step['round'], query=step['query'],
            query_fallback_to_original=step['query_fallback_to_original'],
            read_pages_before=before, selected_pages=selected, actual_new_pages=actual_new,
            read_pages_after=after, candidate_pool=step['candidate_pool'],
            selected_page_read_mapping=step.get('selected_page_read_mapping', []),
            actual_next_image_call=consumer_record,
            model_reported_state=step['state'], controller_raw=step['grounding']['raw'],
            selection_raw=step.get('selection', {}).get('raw'),
            selection_result=step.get('selection_result'),
            recorded_page_increment=increment))
    final = trace['final']
    return dict(policy=trace['policy'], trace_canonical_sha256=canonical_sha256(trace),
        initial_pages=trace['initial_pages'], candidate_legacy_top30=cohort['candidate_pages'],
        rounds=rounds, actual_new_pages=trace['new_pages'], final_pages=trace['final_pages'],
        revised=trace['revised'], model_reported_final=final, final_raw=trace['final_call']['raw'],
        final_answer=trace['final_answer'], stop_reason=trace['stop_reason'],
        completed_rounds=trace['completed_rounds'],
        new_fact_status='Unverified model reports; page membership and quote presence are structural checks only.')


def main(args):
    results = args.results_dir.absolute()
    directory = (args.study_dir or results/'study').absolute()
    transition_path, increments_path = results/'transitions.jsonl', results/'page_increments.jsonl'
    cohort_path, manifest_path = results/'cohort.jsonl', results/'manifest.json'
    transitions = unique_index(load_rows(transition_path), lambda r:r['sample_id'], 'transition ID')
    cohort = unique_index(load_rows(cohort_path), lambda r:r['sample_id'], 'cohort ID')
    expected = set(json.loads(manifest_path.read_text())['selected_sample_ids'])
    if set(transitions) != expected or set(cohort) != expected:
        raise ValueError('Formal transitions/cohort do not match the fixed manifest')
    increments = unique_index(load_rows(increments_path), lambda r:(r['sample_id'],r['arm'],r['round']), 'page increment')
    if any(sid not in expected or arm not in POLICIES for sid,arm,_ in increments):
        raise ValueError('Page increment belongs to an unknown sample/arm')
    evaluation_paths = {arm:results/f'{arm}_eval_gpt6luna.jsonl' for arm in ('A','B','C')}
    evaluations = {arm:unique_index(load_rows(path), lambda r:r['sample_id'], f'{arm} judge ID')
                   for arm,path in evaluation_paths.items()}
    for arm, records in evaluations.items():
        if set(records) != expected:
            raise ValueError(f'Formal {arm} judge output is incomplete')
        for sid, evaluated in records.items():
            transition = transitions[sid]
            if not identity(evaluated) == identity(transition) == identity(cohort[sid]):
                raise ValueError('Full sample identity differs across source records')
            if (evaluated.get('judge_model') != 'gpt-6-luna' or evaluated.get('error')
                    or evaluated.get('score') not in (0,1)):
                raise ValueError('Judge result is unresolved or uses a different judge')
            if (evaluated['predicted_answer'] != transition['predictions'][arm]
                    or evaluated['score'] != transition['correct'][arm]):
                raise ValueError('Transition prediction/label differs from existing judge record')
    selected_ids, categories = select_cases(list(transitions.values()))
    traces, trace_source = read_selected_traces(directory, set(selected_ids), expected, cohort_path)
    cases = []
    for sid in selected_ids:
        row, frozen = transitions[sid], cohort[sid]
        pdf = ROOT/'data/MMLongBench/documents'/row['input']['doc_id']
        digest = sha256(pdf)
        if digest != frozen['pdf_sha256']:
            raise ValueError('Current PDF differs from the frozen formal source')
        arms = {}
        for arm, policy in POLICIES.items():
            trace = traces[sid,policy]
            if (identity(trace) != identity(row) or trace.get('error')
                    or trace['baseline_answer'] != row['predictions']['A']
                    or trace['final_answer'] != row['predictions'][arm]
                    or trace['pdf_sha256'] != digest or trace['initial_pages'] != frozen['initial_pages']):
                raise ValueError('Trace identity/prediction/source differs from frozen formal records')
            arms[arm] = arm_observation(trace, increments, frozen, arm)
        scores = {arm:evaluations[arm][sid]['score'] for arm in ('A','B','C')}
        cases.append(dict(sample_id=sid, selected_for=category_members(row), input=row['input'],
            question_type=row['question_type'], stratum=frozen['stratum'],
            source_pdf_path=str(pdf), source_pdf_sha256=digest,
            initial_pages=frozen['initial_pages'], legacy_initial_retrieval=frozen['initial_retrieval'],
            candidate_legacy_top30=frozen['candidate_pages'],
            original_predictions=row['predictions'], official_judge_scores=scores,
            judge='gpt-6-luna; labels copied after identity and prediction matching, not independently judged here',
            official_score_transitions={f'{left}_to_{right}':dict(from_score=scores[left],to_score=scores[right])
                                        for left,right in [('A','C'),('B','C'),('A','B')]},
            judge_record_sha256={arm:canonical_sha256(evaluations[arm][sid]) for arm in scores},
            transition_canonical_sha256=canonical_sha256(row), arms=arms,
            source_inspection_status='pending',
            source_inspection_questions=[
                'Does each quoted fact actually appear on the cited original physical PDF page, under the reported header/year/unit/basis?',
                'Was the allegedly missing operand/condition already available in initial pages or an alternative initial-page chain?',
                'Does the updated query retrieve a relevant new page; distinguish actual image reads from selected IDs or summary hints?',
                'Which new-page facts add a necessary operand, resolve a condition/conflict, or merely repeat/introduce unrelated information?',
                'Do the accepted revision reason and supporting pages rely on relevant new evidence; distinguish model self-report from verified source facts?',
                'For harm, identify lost initial support, entity/year/unit/denominator drift, computation, or altered refusal; do not replace the official accuracy label.'
            ]))
    source_paths = [transition_path,increments_path,cohort_path,manifest_path,*evaluation_paths.values()]
    output = args.output or results/'case_check_queue.json'
    if output.exists():
        raise FileExistsError(f'Refusing to replace an existing review queue: {output}')
    result = dict(scope='Deterministic formal-case queue for human-style original-PDF inspection; no new accuracy judgments',
        maximum_cases=MAX_CASES, selected_count=len(cases), selected_sample_ids=selected_ids,
        selection_rule='Six fixed directions (C repairs/breaks A, C beats/loses to B, B repairs/breaks A), calculation/comparison jointly prioritized then sample_id; first cover every nonempty direction once, then aim for two per direction within the ten-unique-case cap, then fill remaining slots from the same ordered discordant union. Overlapping cases count in all applicable directions. This selects diagnostic source cases, not an accuracy-evaluation subset.',
        selection_is_exploratory='Direction is chosen from existing judge outcomes; this case queue is not an unbiased estimate of mechanism prevalence.',
        categories=categories, cases=cases, sources={str(path):sha256(path) for path in source_paths},
        trace_source=trace_source, script_sha256=sha256(Path(__file__)),
        model_facts_status='Model quotes are unverified; structural gates do not semantically certify source facts or their relevance.',
        not_an_accuracy_judgment=True)
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as handle:
        handle.write(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(output=str(output),selected_count=len(cases),categories=categories),ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results-dir',type=Path,default=DEFAULT_RESULTS)
    parser.add_argument('--study-dir',type=Path)
    parser.add_argument('--output',type=Path)
    main(parser.parse_args())
