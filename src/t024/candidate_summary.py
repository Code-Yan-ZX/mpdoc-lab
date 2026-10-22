"""Read-only summary of fresh CPU candidate preparation; no model calls."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T024'


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def distribution(values):
    return {'sum': sum(values), 'mean': statistics.mean(values),
            'median': statistics.median(values), 'min': min(values), 'max': max(values)}


def main():
    inputs = [OUT / 'input.jsonl', OUT / 'candidate_provenance.jsonl',
              OUT / 'online_sessions.jsonl', OUT / 'online_requests.jsonl',
              OUT / 'online_cache.json', OUT / 'online_source_manifest.json',
              OUT / 'retrieval_freeze_v2.json',
              ROOT / 'research/results/T021/revision_v2/formal/sd/results.jsonl',
              Path(__file__)]
    cohort = read(inputs[0])
    prepared = read(inputs[1])
    assert len(prepared) == len(cohort) == 80
    assert len({item['sample_id'] for item in prepared}) == 80
    assert {item['sample_id'] for item in prepared} == {item['sample_id'] for item in cohort}
    cohort_index = {item['sample_id']: item for item in cohort}
    sessions = read(inputs[2])
    ledger = read(inputs[3])
    cache = json.loads(inputs[4].read_text())['entries']
    old = {item['sample_id']: item for item in read(inputs[7])}
    assert len(cache) == 80
    assert len(ledger) == 160
    assert Counter(item['event'] for item in ledger) == {'start': 80, 'end': 80}
    assert all(item.get('status') == 'complete' for item in ledger if item['event'] == 'end')
    assert sum(item['new_online_queries'] for item in sessions) == 80
    details = []
    for item in prepared:
        sid = item['sample_id']
        current = cohort_index[sid]
        public = {key: current['input'][key] for key in ['doc_id', 'question']}
        assert item['public_input'] == public
        assert cache[item['identity_key']]['top_pages'] == item['candidate_pages']
        scores = item['score_trace']['scores']
        rank = [page for page, _ in sorted(enumerate(scores, 1), key=lambda pair: pair[1], reverse=True)[:30]]
        assert rank == item['candidate_pages']
        assert item['presented_pages'] == sorted(rank)
        assert item['same_candidate_set'] == (set(rank) == set(item['cached_candidate_pages']))
        assert item['same_candidate_rank'] == (rank == item['cached_candidate_pages'])
        assert item['llm_requests'] == item['network_attempts'] == 0
        original = old[sid]
        assert {key: original['input'][key] for key in ['doc_id', 'question']} == public
        old_candidates = original.get('candidates', [])
        previous = old_candidates[0]['candidates'] if old_candidates else None
        if previous is not None:
            assert old_candidates[0]['question_used'] == public['question']
        details.append({'sample_id': sid, 'group': current['group'],
                        'document_pages': item['score_trace']['page_count'],
                        'same_cached_online_candidate_set': item['same_candidate_set'],
                        'same_cached_online_candidate_rank': item['same_candidate_rank'],
                        'candidate_intersection': item['intersection_pages'],
                        'T021_first_online_candidates_present': previous is not None,
                        'fresh_matches_T021_first_rank': rank == previous if previous is not None else None,
                        'fresh_matches_T021_first_set': set(rank) == set(previous) if previous is not None else None})
    available = [item for item in details if item['T021_first_online_candidates_present']]
    summary = {
        'task': 'T024 candidate source preparation, no LLM calls',
        'cases': len(prepared), 'documents': len({item['public_input']['doc_id'] for item in prepared}),
        'candidate_sets_same': sum(item['same_candidate_set'] for item in prepared),
        'candidate_sets_different': sum(not item['same_candidate_set'] for item in prepared),
        'candidate_rank_same': sum(item['same_candidate_rank'] for item in prepared),
        'candidate_rank_different': sum(not item['same_candidate_rank'] for item in prepared),
        'documents_at_most30_pages': sum(item['score_trace']['page_count'] <= 30 for item in prepared),
        'same_candidates_by_group': dict(Counter(item['group'] for item in details if item['same_cached_online_candidate_set'])),
        'different_candidates_by_group': dict(Counter(item['group'] for item in details if not item['same_cached_online_candidate_set'])),
        'fresh_vs_historical_official_first_retrieval': {
            'compared': len(available), 'missing_historical_records': len(details) - len(available),
            'same_rank': sum(item['fresh_matches_T021_first_rank'] for item in available),
            'same_set': sum(item['fresh_matches_T021_first_set'] for item in available),
            'purpose': 'Description of reproducibility only; historical records never replace fresh encoding.'},
        'cost': {
            'preparation_processes': len(sessions),
            'fresh_query_encodings': sum(item['new_online_queries'] for item in sessions),
            'process_wall_seconds': sum(item['process_wall_seconds'] for item in sessions),
            'model_load_wall_seconds': sum(item['model_load_wall_seconds'] for item in sessions),
            'cached_resource_read_wall_seconds': sum(item['cache_read_wall_seconds'] for item in sessions),
            'online_query_wall_seconds': distribution([item['wall_seconds'] for item in prepared]),
            'online_query_cpu_seconds': distribution([item['cpu_seconds'] for item in prepared]),
            'timing_seconds': {key: distribution([item['timing'][key] for item in prepared])
                              for key in prepared[0]['timing']},
            'llm_requests': sum(item['llm_requests'] for item in prepared),
            'network_attempts': sum(item['network_attempts'] for item in sessions),
            'gpu_used': False,
            'scope': 'CPU query preparation and existing-cache lookup only. Shared historical page embeddings '
                     'and historical cache generation cost are excluded. Startup is charged for both '
                     'the smoke process and resumed process. LLM generation/QA costs are reported separately.'},
        'interpretation': 'Cache vs online is a resource-source diagnostic under the fixed T021 CPU float32 '
                          'online definition. It does not isolate memoization itself or prove that '
                          'numeric precision alone caused a historical ranking difference. Rank-only '
                          'changes have no navigation exposure because prompts sort physical page numbers.',
        'input_sha256': {str(path): sha(path) for path in inputs},
        'details': details,
    }
    preflight_path = OUT / 'preflight_mpdoc/online_sessions.jsonl'
    preflight = read(preflight_path)
    summary['excluded_preflight'] = {
        'source': str(preflight_path), 'source_sha256': sha(preflight_path),
        'reason': 'mpdoc environment differed from the fixed T021 SD docmemo interpreter/dependencies',
        'query_encodings': sum(item['new_online_queries'] for item in preflight),
        'wall_seconds': sum(item['process_wall_seconds'] for item in preflight),
        'downstream_llm_requests': 0,
        'excluded_from_candidate_comparison': True,
    }
    summary['actual_overall_candidate_preparation'] = {
        'query_encodings_including_excluded_preflight': summary['cost']['fresh_query_encodings'] + summary['excluded_preflight']['query_encodings'],
        'wall_seconds_including_excluded_preflight': summary['cost']['process_wall_seconds'] + summary['excluded_preflight']['wall_seconds'],
        'wall_budget_seconds': 7200,
    }
    target = OUT / 'candidate_summary.json'
    target.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({key: value for key, value in summary.items()
                      if key not in ['details', 'input_sha256']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
