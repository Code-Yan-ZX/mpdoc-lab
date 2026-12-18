"""Offline descriptive comparison of completed T051 with the T049 DocLens baseline."""
import argparse
import contextlib
import csv
import io
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t045.analysis import PAIR_FIELDS, paired_comparisons
from src.t048 import grade as old
from src.t048.common import digest, rows, sha
from src.t051 import analysis as new_analysis
from src.t051 import grade as new_grade
from src.t051.common import ARMS, OUT, load_frozen, save


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan-sha256', required=True)
    args = p.parse_args()
    complete = json.loads((OUT / 'workflow_complete.json').read_text())
    if complete['plan_sha256'] != args.plan_sha256 or sha(OUT / 'plan.json') != args.plan_sha256:
        raise ValueError('T051 completion or frozen plan differs')
    t049 = ROOT / 'research/results/T049'
    audit = json.loads((t049 / 'independent_final_audit.json').read_text())
    if audit['status'] != 'PASS' or sha(t049 / 'summary.json') != audit['summary_sha256']:
        raise ValueError('Completed T049 audit absent or summary changed')
    for path, expected in audit['input_snapshot_sha256'].items():
        if sha(path) != expected:
            raise ValueError('T049 audited snapshot changed: ' + path)
    with contextlib.redirect_stdout(io.StringIO()):
        summary = new_analysis.analyze_directory()
    if summary['status'] != 'complete' or summary['validation_errors']:
        raise ValueError('T051 full generation/judge audit did not pass')
    plan, ph, public = load_frozen()
    truths = old.index_cases(rows(plan['artifacts']['truth_cases']['path']), 'T051 truths')
    baselines = old.index_arms(rows(t049 / 'judgments.jsonl'), 'T049 labels')
    newlabels = new_grade.index_arms(rows(OUT / 'judgments.jsonl'), 'T051 labels')
    cases = [case for case in public if case['split'] == 'formal']
    if len(cases) != 160:
        raise ValueError('Formal cohort is not 160')
    scores = {arm: {} for arm in ('B_doclens', *ARMS)}
    for case in cases:
        sid = case['sample_id']; truth = truths[sid]
        for arm, table in [('B_doclens', baselines), *((arm, newlabels) for arm in ARMS)]:
            label = table[arm, sid]
            if (label.get('unresolved_judge') is not False or not old.binary(label.get('score'))
                    or label['full_input_sha256'] != digest(truth['input'])
                    or label['pdf_sha256'] != case['pdf_sha256'] or label['split'] != 'formal'):
                raise ValueError('Cohort or label binding differs: ' + arm + ' ' + sid)
            scores[arm][sid] = int(label['score'])
    pairs = paired_comparisons(cases, scores, list(scores), 'formal', replicates=20000, seed=20261028051)
    doclens_pairs = [item for item in pairs if item['arm_a'] == 'B_doclens']
    result = dict(status='complete_descriptive_posthoc', t051_plan_sha256=ph,
        t049_final_audit_sha256=sha(t049 / 'independent_final_audit.json'),
        cases=160, correct={arm:sum(v.values()) for arm,v in scores.items()}, paired=doclens_pairs,
        limitations=['B uses multi-candidate sampling and different online compute; this is not an equal-compute comparison.',
                     'Same exposed development cohort; posthoc descriptive comparison, not independent confirmation or external SOTA.',
                     'T049 preserves prior unknown generation attempts and T051 uses a separate model process.'],
        model_api_calls=0, judge_api_calls=0)
    save(OUT / 'posthoc_doclens_comparison.json', result)
    with (OUT / 'posthoc_doclens_paired.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=PAIR_FIELDS, lineterminator='\n')
        writer.writeheader(); writer.writerows(doclens_pairs)
    print(json.dumps({'status':result['status'],'correct':result['correct']}))


if __name__ == '__main__':
    main()
