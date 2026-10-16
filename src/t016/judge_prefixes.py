"""Judge saved endpoints, reusing exact identities/predictions across endpoints.

No document model is invoked. Uses the standing gpt-6-luna judge and unchanged
repository prompt through scripts.judge_resumable. Can resume interrupted runs.
"""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.judge_resumable import main as judge


def main():
    directory = ROOT/'research/results/T016'
    reuse = sorted((ROOT/'research/results/T015').glob('*_eval_gpt6luna.jsonl'))
    manifest = json.loads((directory/'manifest.json').read_text())
    if manifest['n_samples'] != 80:
        raise ValueError('This quick diagnostic is limited to the preselected 80 rows')
    for policy in ('fixed', 'operator', 'generic'):
        for suffix in ('r1', 'r2', 'r3', 'selected_qa', 'off'):
            arm = f'{policy}_{suffix}'
            output = directory/f'{arm}_eval_gpt6luna.jsonl'
            sys.argv = ['judge_resumable', '--input', str(directory/f'{arm}_predictions.jsonl'),
                        '--output', str(output), '--model', 'gpt-6-luna', '--workers', '48',
                        '--reuse', *map(str, reuse)]
            judge()
            reuse.append(output)


if __name__ == '__main__':
    main()
