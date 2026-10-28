"""Merge all fixed E/F discordance reviews without changing standing labels."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t045.common import OUT, rows, save, sha


def main():
    summary_path = OUT / 'completed_method_view/summary.json'
    summary = json.loads(summary_path.read_text())
    assert summary['status'] == 'complete' and not summary['validation_errors']
    labels = {(r['arm'], r['sample_id']): r for r in rows(OUT / 'judgments.jsonl')
              if r['split'] == 'formal' and r['arm'] in ('E_plain', 'F_context')}
    ids = {sid for arm, sid in labels if arm == 'E_plain'}
    assert len(ids) == 160
    expected = {sid for sid in ids if labels['E_plain', sid]['score'] != labels['F_context', sid]['score']}
    assert len(expected) == 29
    records, sources = {}, {}
    for shard in (1, 2, 3):
        path = OUT / f'source_review_{shard}.json'
        data = json.loads(path.read_text())
        sources[str(path)] = sha(path)
        for case in data['cases']:
            sid = case['sample_id']
            assert sid in expected and sid not in records
            scores = {a: labels[a, sid]['score'] for a in ('E_plain', 'F_context')}
            direction = 'F_win' if scores['F_context'] == 1 else 'F_loss'
            assert case.get('direction', case.get('standing_direction')) == direction
            category = case.get('source_category', case.get('sourcecategory'))
            assert category == summary['source_intervention']['descriptors'][sid]['category']
            source = case.get('source_review', {})
            if shard == 1:
                assert case['standing_scores'] == scores
                compatible = source['retrieval_repair_compatible']
                field = 'causal_context_field_identified'
                flag, branch = source[field], source['primary_divergence']
            elif shard == 2:
                assert {a: case['standing_judgments'][a]['score'] for a in scores} == scores
                compatible = source['support_added_to_F_actual_QA']
                field = 'correct_support_uniquely_added_to_F_cards'
                flag, branch = source[field], source['primary_branch']
            else:
                compatible = case['retrieval_repair_compatible_at_actual_QA_page_level']
                field = 'context_added_correct_support_absent_in_E'
                flag, branch = case[field], case['primary_branch']
            assert type(compatible) is bool and type(flag) is bool
            if compatible:
                assert direction == 'F_win' and category == 'cards_changed'
            records[sid] = dict(sample_id=sid, standing_scores=scores, direction=direction,
                                source_category=category, primary_branch=branch,
                                added_actual_QA_support_compatible=compatible,
                                reviewer_specific_field=field, reviewer_specific_flag=flag,
                                review_file=str(path), review_file_sha256=sha(path))
    assert records.keys() == expected
    output = dict(
        study='T045', status='all_29_discordances_reviewed', standing_scores_changed=False,
        new_generation_calls=0, new_judge_calls=0, complete_formal_denominator=160,
        formal_summary_path=str(summary_path), formal_summary_sha256=sha(summary_path),
        review_sources=sources, cases=[records[sid] for sid in sorted(records)],
        covered_discordances=len(records), F_wins=sum(r['direction'] == 'F_win' for r in records.values()),
        F_losses=sum(r['direction'] == 'F_loss' for r in records.values()),
        identical_navigation_payload_and_seed_negative_ids=sorted(sid for sid, r in records.items() if r['source_category'] != 'cards_changed'),
        added_actual_QA_support_compatible_ids=sorted(sid for sid, r in records.items() if r['added_actual_QA_support_compatible']),
        reviewer_specific_positive_flag_ids=sorted(sid for sid, r in records.items() if r['reviewer_specific_flag']),
        interpretation='Five observed F wins are compatible with adding actual correct QA support absent from E. This is not identification of a particular context field, an independent accuracy judgment, or proof of a new mechanism. Review-specific field definitions differ and must not be pooled as a common success metric.',
        limitations=[
            'All 160 standing labels and all 29 discordances remain unchanged; none is removed for ambiguity.',
            'Some answer counts, printed/physical page addresses, scope interpretations, and global absence claims remain ambiguous or incompletely certified; see each review.',
            'Exact input/seed equality in four negative cases excludes attribution of those cases to the card intervention, but does not establish a unique implementation cause of output variation.',
            'The positive full-sample point estimate remains uncertain and the prototype is below the original baseline; this review authorizes no automatic training, prompt tuning or expansion.',
        ],
    )
    save(OUT / 'source_review_summary.json', output)
    print(json.dumps({k: output[k] for k in ('status', 'covered_discordances', 'F_wins', 'F_losses', 'added_actual_QA_support_compatible_ids', 'reviewer_specific_positive_flag_ids')}))


if __name__ == '__main__':
    main()
