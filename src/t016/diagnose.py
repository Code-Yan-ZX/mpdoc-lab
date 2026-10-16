"""Offline preparation/analysis of historical trajectories; never generates answers.

Run prepare before judging; analyze requires every fixed 80-row endpoint evaluated.
GT page overlap is a diagnostic proxy, never a complete-evidence certification.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.t015.analyze import correct, metadata_identity, paired, explicit_refusal

POLICIES = ('fixed', 'operator', 'generic')


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def save_rows(path, value):
    path.write_text(''.join(json.dumps(row, ensure_ascii=False)+'\n' for row in value))


def fingerprint(row):
    answer = row.get('predicted_answer', row.get('final_answer', ''))
    return json.dumps([metadata_identity(row), answer], ensure_ascii=False, sort_keys=True)


def legacy_audit(path):
    samples = []
    current = None
    for line in path.open():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        if 'answer' in row and 'evidence_pages' in row:
            current = dict(input=row, retrievals=[], qa=[])
            samples.append(current)
        elif current is not None and 'response_type' in row:
            current['qa'].append(row)
        elif current is not None and 'relevant_pages' in row:
            current['retrievals'].append(row)
    return dict(
        source=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        n=len(samples),
        retrieval_read_counts=dict(Counter(f"{len(r['retrievals'])}/{len(r['qa'])}" for r in samples)),
        reader_response_types=dict(Counter(q['response_type'] for r in samples for q in r['qa'])),
        second_retrieval_same_pages=sum(len(r['retrievals']) > 1 and
            r['retrievals'][0]['relevant_pages'] == r['retrievals'][1]['relevant_pages'] for r in samples),
        second_retrieval_original_question=sum(len(r['retrievals']) > 1 and
            r['retrievals'][1]['question'] == r['input']['question'] for r in samples),
        query_update_without_next_read=sum(any(q['response_type'] == 'query_update' for q in r['qa'])
                                          and len(r['qa']) == 1 for r in samples),
        unknowns=['Historical log lacks raw QA finish_reason and usage; original != proven truncation.',
                  'Repeated retrieval messages may be autogen-cache hits; physical request count is unknown.'])


def sample_manifest(traces, n=80):
    groups = {key: [] for key in ('NA', 'single', 'multi')}
    for sid, trace in sorted(traces.items()):
        sample = trace['input']
        key = 'NA' if sample['answer'] == 'Not answerable' else 'multi' if len(sample['evidence_pages']) >= 2 else 'single'
        groups[key].append(sid)
    rng = random.Random(2026101601)
    quotas = {key: n*len(ids)//len(traces) for key, ids in groups.items()}
    order = sorted(groups, key=lambda key: n*len(groups[key])/len(traces)-quotas[key], reverse=True)
    for key in order[:n-sum(quotas.values())]:
        quotas[key] += 1
    chosen = sorted(sid for key, ids in groups.items() for sid in rng.sample(ids, quotas[key]))
    return dict(n_samples=n, seed=2026101601, selected_sample_ids=chosen, strata=quotas,
                selection='proportional stratification of existing 240-row pilot; sorted IDs, seeded random sample',
                scope='exploratory reuse of observed pilot; no held-out method claim')


def prefix_rows(trace):
    out = []
    for index, state in enumerate(trace['rounds']):
        prefix = trace['calls'][:2*(index+1)]
        qa = [call for call in prefix if call['stage'] == 'qa']
        base = dict(sample_id=trace['sample_id'], input=trace['input'],
                    final_answer=state['qa_answer'], error=trace.get('error'),
                    pages=state['pages'], qa_parse_valid=state['qa_parse_valid'],
                    qa_round=index+1, qa_calls=len(qa), policy=trace['policy'],
                    qa_tokens=sum(call['usage']['total_tokens'] for call in qa),
                    policy_calls=len(prefix),
                    policy_tokens=sum(call['usage']['total_tokens'] for call in prefix))
        out.append((f"{trace['policy']}_r{index+1}", base))
    selected = dict(out[trace['selected_round']-1][1])
    out.append((f"{trace['policy']}_selected_qa", selected))
    endpoint = dict(selected, final_answer=trace['final_answer_off'])
    out.append((f"{trace['policy']}_off", endpoint))
    return out


def prepare(args):
    args.output.mkdir(parents=True, exist_ok=True)
    traces = {pol: {r['sample_id']: r for r in rows(args.source/f'{pol}_traces.jsonl')} for pol in POLICIES}
    expected = set(json.loads((args.source/'manifest.json').read_text())['selected_sample_ids'])
    for policy, items in traces.items():
        if set(items) != expected or len(items) != 240:
            raise ValueError(f'Incomplete cohort: {policy}')
        for row in items.values():
            if row.get('error') or len(row['rounds']) != 3:
                raise ValueError('Cannot silently discard an errored/incomplete trajectory')
    manifest = sample_manifest(traces['fixed'])
    dest = args.output/'manifest.json'
    if dest.exists() and json.loads(dest.read_text()) != manifest:
        raise ValueError('Existing manifest differs')
    save(dest, manifest)
    known = {}
    for path in sorted(args.source.glob('*_eval_gpt6luna.jsonl')):
        for row in rows(path):
            if row.get('score') in (0, 1) and not row.get('error'):
                known[fingerprint(row)] = row
    arms = {}
    for items in traces.values():
        for sid in manifest['selected_sample_ids']:
            for arm, row in prefix_rows(items[sid]):
                arms.setdefault(arm, []).append(row)
    novel = set()
    for arm, predictions in arms.items():
        save_rows(args.output/f'{arm}_predictions.jsonl', predictions)
        novel.update(fingerprint(row) for row in predictions if fingerprint(row) not in known)
    save(args.output/'prepare_summary.json', dict(novel_unique_judge_predictions=len(novel),
        endpoints=len(arms), n_predictions=sum(map(len, arms.values())),
        generation_calls=0, observed_rounds=[1,2,3], unobserved_rounds=[5,8]))
    save(args.output/'legacy_audit.json', legacy_audit(ROOT/'research/results/T002/logs/full_R2.log'))
    peer={}
    for arm in ('R1','R3'):
        path=ROOT/f'research/results/T002/full_{arm}_trace.jsonl'
        observations=rows(path)
        peer[arm]=dict(source=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            response_types=dict(Counter(r['response_type'] for r in observations if 'response_type' in r)),
            candidate_rounds=dict(Counter(r['round'] for r in observations if 'candidates' in r)),
            retrieval_outputs=sum('pages_for_qa' in r for r in observations),
            caveat='Historical sample_id is only doc_id; do not group these events as unique questions. No second QA in the max_round=3 schedule; some failures lack a QA event.')
    peer_source=Path('/home/yzx/doct/artifacts/DocMemo/pipeline/groupchat_controller.py')
    if peer_source.exists():
        peer['controller_source']=dict(path=str(peer_source),sha256=hashlib.sha256(peer_source.read_bytes()).hexdigest(),
            source=peer_source.read_text())
    save(args.output/'docmemo_loop_audit.json',peer)
    top_path=ROOT/'data/MMLongBench/query_top_pages/top_pages_k30_full.json'
    top_entries=json.loads(top_path.read_text())['entries']
    pools={(r['doc_id'],' '.join(r['question'].split())):set(map(int,r['top_pages'][:30]))
           for r in top_entries.values()}
    diagnostics, details = {}, []
    for policy, items in traces.items():
        rounds = []
        for index in range(3):
            changes = Counter()
            for sid, trace in items.items():
                state = trace['rounds'][index]
                pages = set(state['pages'])
                before = set(trace['rounds'][index-1]['pages']) if index else set()
                annotated = set(trace['evidence_pages'])
                nonempty = bool(annotated) and trace['input']['answer'] != 'Not answerable'
                changes['rows'] += 1
                changes['new_pages'] += len(pages-before)
                changes['new_annotated_pages_answerable'] += len((pages-before)&annotated) if nonempty else 0
                changes['answerable_with_annotations'] += int(nonempty)
                changes['all_annotated_pages_seen'] += int(nonempty and annotated <= pages)
                changes['any_annotated_page_seen'] += int(nonempty and bool(annotated & pages))
                changes['format_invalid'] += int(not state['qa_parse_valid'])
                changes['finish_length'] += int(state['qa']['finish_reason'] == 'length')
                changes['changed_raw_answer'] += int(index > 0 and state['qa_answer'] != trace['rounds'][index-1]['qa_answer'])
                details.append(dict(sample_id=sid, policy=policy, round=index+1,
                    answerable=trace['input']['answer'] != 'Not answerable',
                    new_pages=sorted(pages-before), new_annotated_pages=sorted((pages-before)&annotated),
                    missing_annotated_pages=sorted(annotated-pages),
                    annotation_proxy_only=True, selected_round=trace['selected_round']))
            rounds.append(dict(round=index+1, **changes))
        early = [r for r in items.values() if r['selected_round'] < 3]
        answerable=[r for r in items.values() if r['input']['answer'] != 'Not answerable' and r['evidence_pages']]
        diagnostics[policy] = dict(n=len(items), rounds=rounds,
            selected_rounds=dict(Counter(r['selected_round'] for r in items.values())),
            early_stop_n=len(early),
            early_answerable_with_missing_annotated_pages=sum(r['input']['answer'] != 'Not answerable' and
                bool(set(r['evidence_pages'])-set(r['pages_used'])) for r in early),
            annotated_answerable_n=len(answerable),
            candidate_pool_contains_all_annotations=sum(set(r['evidence_pages']) <=
                pools[(r['doc_id'],' '.join(r['question'].split()))] for r in answerable),
            final_read_missing_annotations_inside_pool=sum(bool((set(r['evidence_pages'])-
                set(r['rounds'][-1]['pages'])) & pools[(r['doc_id'],' '.join(r['question'].split()))]) for r in answerable),
            final_read_missing_annotations_outside_pool=sum(bool(set(r['evidence_pages'])-
                pools[(r['doc_id'],' '.join(r['question'].split()))]) for r in answerable),
            evidence_limit='Annotated page overlap is not verified facts, necessary-page recall, or evidence completeness.')
    save(args.output/'trace_diagnostics.json', diagnostics)
    save_rows(args.output/'page_transitions.jsonl', details)
    save(args.output/'sources.json', {str(p):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [top_path,args.source/'manifest.json', *[args.source/f'{pol}_traces.jsonl' for pol in POLICIES]]})
    print((args.output/'prepare_summary.json').read_text())


def analyze(args):
    manifest = json.loads((args.output/'manifest.json').read_text())
    expected = set(manifest['selected_sample_ids'])
    evaluations, predictions, summary = {}, {}, {}
    curve = []
    for path in sorted(args.output.glob('*_predictions.jsonl')):
        arm = path.name.removesuffix('_predictions.jsonl')
        preds = {r['sample_id']:r for r in rows(path)}
        evs = {r['sample_id']:r for r in rows(args.output/f'{arm}_eval_gpt6luna.jsonl')}
        if set(preds) != expected or set(evs) != expected:
            raise ValueError(f'Incomplete endpoint {arm}')
        for sid in expected:
            if fingerprint(preds[sid]) != fingerprint(evs[sid]) or evs[sid].get('judge_model') != 'gpt-6-luna':
                raise ValueError(f'Mismatched judge identity/answer: {arm}/{sid}')
        evaluations[arm], predictions[arm] = evs, preds
        metrics = {}
        for group in ('all', 'A', 'NA'):
            ids = {sid for sid in expected if group == 'all' or
                   (preds[sid]['input']['answer'] == 'Not answerable') == (group == 'NA')}
            metrics[group] = dict(n=len(ids), correct=sum(correct(evs[sid]) for sid in ids),
                accuracy_pct=100*sum(correct(evs[sid]) for sid in ids)/len(ids),
                explicit_refusals=sum(explicit_refusal(preds[sid]['final_answer']) for sid in ids))
        metrics['mean_qa_tokens'] = sum(r['qa_tokens'] for r in preds.values())/len(expected)
        metrics['mean_policy_tokens'] = sum(r['policy_tokens'] for r in preds.values())/len(expected)
        metrics['mean_policy_calls'] = sum(r['policy_calls'] for r in preds.values())/len(expected)
        metrics['format_invalid'] = sum(not r['qa_parse_valid'] for r in preds.values())
        summary[arm] = metrics
        if '_r' in arm:
            curve.append(dict(arm=arm, round=int(arm[-1]), accuracy_pct=metrics['all']['accuracy_pct'],
                mean_qa_calls=int(arm[-1]), mean_qa_tokens=metrics['mean_qa_tokens'],
                mean_policy_calls=metrics['mean_policy_calls'], mean_policy_tokens=metrics['mean_policy_tokens']))
    contrasts = {}
    for policy in POLICIES:
        for a, b in [(f'{policy}_r3',f'{policy}_r1'), (f'{policy}_r2',f'{policy}_r1'),
                     (f'{policy}_selected_qa',f'{policy}_r3'), (f'{policy}_off',f'{policy}_selected_qa')]:
            contrasts[a+' - '+b] = paired(evaluations[a], evaluations[b], expected, resamples=100000, seed=1601)
    for a,b in [('operator_r3','fixed_r3'),('operator_r3','generic_r3'),('operator_off','generic_off')]:
        contrasts[a+' - '+b] = paired(evaluations[a], evaluations[b], expected, resamples=100000, seed=1601)
    save(args.output/'metrics.json', dict(n=80, judge='gpt-6-luna', scope='exploratory, no new generation',
        endpoints=summary, paired=contrasts, warning='All comparisons unadjusted; no 5/8-round quality observation.'))
    with (args.output/'budget_curve.csv').open('w') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(curve[0]),lineterminator='\n');writer.writeheader();writer.writerows(curve)
    # A diagnostic case pack; labels are proxies and require original-page inspection.
    cases=[]
    for policy in POLICIES:
        for sid in sorted(expected):
            pred=predictions[f'{policy}_r3'][sid]
            if pred['input']['answer']=='Not answerable' or correct(evaluations[f'{policy}_r3'][sid]):
                continue
            pages=set(pred['pages']);gt=set(pred['input']['evidence_pages'])
            cases.append(dict(sample_id=sid,policy=policy,input=pred['input'],pages=sorted(pages),
                prediction=pred['final_answer'],
                triage='annotated_pages_missing' if gt-pages else 'annotated_pages_seen_reader_or_composition_unresolved',
                manual_chain_verified=False))
    save_rows(args.output/'failure_inventory.jsonl', cases)
    print(json.dumps({arm:m['all'] for arm,m in summary.items()},ensure_ascii=False,indent=2))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=['prepare','analyze'])
    parser.add_argument('--source',type=Path,default=ROOT/'research/results/T015')
    parser.add_argument('--output',type=Path,default=ROOT/'research/results/T016')
    args=parser.parse_args()
    (prepare if args.mode=='prepare' else analyze)(args)


if __name__=='__main__':
    main()
