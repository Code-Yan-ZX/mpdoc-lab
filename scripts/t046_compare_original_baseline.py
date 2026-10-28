"""Explicitly post-hoc A/C2 development comparison; no model calls."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t045.common import ART, OUT, rows, sha, save, digest
from src.t045.analysis import generation_fingerprint, paired_comparisons
from src.t046.common import OUT as O46


def main():
    a_summary, b_summary = OUT / 'completed_method_view/summary.json', O46 / 'summary.json'
    assert json.loads(a_summary.read_text())['status'] == 'complete'
    assert json.loads(b_summary.read_text())['status'] == 'complete'
    cases = [c for c in rows(ART / 'cases.jsonl') if c['split'] == 'formal']
    paths = {'A_sd': OUT / 'arms/A_sd/results.jsonl', 'C2_zero_bm25_fallback': O46 / 'results.jsonl'}
    labels = {'A_sd': OUT / 'judgments.jsonl', 'C2_zero_bm25_fallback': O46 / 'judgments.jsonl'}
    plans = {'A_sd': sha(OUT / 'plan.json'), 'C2_zero_bm25_fallback': sha(O46 / 'plan.json')}
    scores = {}
    for arm, path in paths.items():
        results = [r for r in rows(path) if r['split'] == 'formal']
        judgments = [r for r in rows(labels[arm]) if r['split'] == 'formal' and r['arm'] == arm]
        rmap, jmap = ({r['sample_id']: r for r in records} for records in (results, judgments))
        assert len(cases) == len(results) == len(judgments) == len(rmap) == len(jmap) == 160
        scores[arm] = {}
        for case in cases:
            sid = case['sample_id']; r, j = rmap[sid], jmap[sid]
            assert r['plan_sha256'] == j['plan_sha256'] == plans[arm]
            assert j['unresolved_judge'] is False and type(j['score']) is int and j['score'] in (0, 1)
            assert j['generation_fingerprint'] == generation_fingerprint(r, case)
            assert j['predicted_answer'] == r['predicted_answer'] and r['input_sha256'] == digest(case['input'])
            scores[arm][sid] = j['score']
    pair = paired_comparisons(cases, scores, list(paths), 'formal', seed=20261028046)[0]
    groups = {}
    for group in sorted({c['group'] for c in cases}):
        ids = [c['sample_id'] for c in cases if c['group'] == group]
        groups[group] = dict(n=len(ids), correct={a: sum(scores[a][s] for s in ids) for a in paths},
                            C2_wins=sum(scores['C2_zero_bm25_fallback'][s] > scores['A_sd'][s] for s in ids),
                            C2_losses=sum(scores['C2_zero_bm25_fallback'][s] < scores['A_sd'][s] for s in ids))
    result = dict(
        status='complete_exploratory_posthoc', primary_plan_unchanged=True,
        comparison_not_preregistered_as_primary=True, source_T045_plan_sha256=plans['A_sd'],
        source_T046_plan_sha256=plans['C2_zero_bm25_fallback'],
        T045_completed_view_sha256=sha(a_summary), T046_summary_sha256=sha(b_summary),
        reporting_script_sha256=sha(__file__), pair=pair, by_group=groups,
        oracle_union_correct=pair['both_correct'] + pair['b_wins'] + pair['b_losses'],
        oracle_not_implemented=True,
        interpretation='No demonstrated superiority to original A. This cross-study development contrast and ground-truth-assisted two-candidate oracle count do not establish a selectable policy or SOTA. The oracle is not an upper bound on a new model that may generate other answers.',
    )
    save(O46 / 'posthoc_original_baseline_comparison.json', result)
    print(json.dumps(dict(pair=pair, by_group=groups, oracle_union_correct=result['oracle_union_correct'])))


if __name__ == '__main__':
    main()
