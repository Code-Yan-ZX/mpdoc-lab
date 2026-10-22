"""Record a source-guard rejection and rebind a cost-only fix before generation."""
from pathlib import Path
import datetime
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T024'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    old_path = OUT / 'freeze.json'
    assert sha(old_path) == '50413cab79870e75c599a6bdc2a247977c6e33b307eb06bfb2742cd746bf60fe'
    assert not (OUT / 'arms').exists(), 'Generation must not have begun'
    assert not (OUT / 'judgments.jsonl').exists()
    frozen = json.loads(old_path.read_text())
    grade = str(ROOT / 'src/t024/grade.py')
    assert frozen['sources'][grade] == 'b9251e357bb488bb6dfeedc38414c97a7fb5162a5d0028d5605a52f787008611'
    assert sha(grade) == 'da8753db9fa151a4a92f299be9eeaad685555a974b04b58596239d8ebd3bf6ee'
    for path, expected in frozen['sources'].items():
        if path != grade:
            assert sha(path) == expected, path
    for path, expected in frozen['resources'].items():
        assert sha(path) == expected, path
    assert sha(OUT / 'plan.json') == frozen['plan_sha256']
    assert sha(OUT / 'cohort.jsonl') == frozen['cohort_sha256']
    preserved = OUT / 'preflight_generation_freeze_v1.json'
    assert not preserved.exists()
    shutil.copyfile(old_path, preserved)
    rejection = OUT / 'logs/smoke.log'
    assert 'Frozen source changed:' in rejection.read_text()
    shutil.copyfile(rejection, OUT / 'logs/smoke_rejected_source_guard.log')
    frozen['version'] = 'T024_generation_freeze_v2'
    frozen['sources'][grade] = sha(grade)
    frozen['sources'][str(Path(__file__).resolve())] = sha(__file__)
    frozen['pre_generation_source_guard_correction'] = {
        'recorded_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'previous_freeze_path': str(preserved),
        'previous_freeze_sha256': sha(preserved),
        'rejected_run_log_sha256': sha(OUT / 'logs/smoke_rejected_source_guard.log'),
        'physical_generation_requests_before_correction': 0,
        'changed_source': grade,
        'reason': 'Cost-only additive frontend timing fix raced with generation freeze; guard rejected before any worker or request. Plan, cohort, generation, evaluator and budgets unchanged.',
    }
    old_path.write_text(json.dumps(frozen, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'new_freeze_sha256': sha(old_path), 'plan_sha256': frozen['plan_sha256'], 'generation_requests': 0}))


if __name__ == '__main__':
    main()
