"""Match T049 discordances to local V2 corrections; no new labels or API calls."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t048.common import save


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    out = ROOT / 'research/results/T049'
    correction = Path('/home/yzx/doct/artifacts/datasets/MMLongBench-Doc-V2/data/corrections/corrections.json')
    index = {(v['doc_id'], v['question']): v for v in json.loads(correction.read_text())}
    matches = []
    for direction, name in [('B_win', 'b_vs_a_source_wins.json'), ('B_loss', 'b_vs_a_source_losses.json')]:
        for item in json.loads((out / name).read_text())['cases']:
            pdf = item.get('pdf_path') or item.get('pdf', {}).get('path')
            found = index.get((Path(pdf).name, item['question']))
            if found:
                matches.append(dict(sample_id=item['sample_id'], direction=direction,
                    doc_id=found['doc_id'], question=found['question'], dispute_type=found['dispute_type'],
                    old_answer=found['benchmark_answer'], corrected_answer=found.get('manual_answer'),
                    corrected_evidence_pages=found.get('manual_evidence_pages'), note=found.get('note')))
    result = dict(status='complete_descriptive_matching', matched_cases=matches, cases_checked=36,
        correction_path=str(correction), correction_sha256=sha(correction),
        source_sha256={n:sha(out/n) for n in ('b_vs_a_source_wins.json','b_vs_a_source_losses.json')},
        limitations=['Exact original document and question matching only; revised question text is not joined.',
            'V2 uses the same exposed documents and is not an independent confirmation set.',
            'No predictions were regraded and original T049 scores are unchanged.'],
        generation_api_calls=0, judge_api_calls=0)
    save(out/'v2_correction_match.json', result)
    print(json.dumps({'cases_checked':36, 'matches':[x['sample_id'] for x in matches]}))


if __name__ == '__main__': main()
