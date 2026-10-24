"""Complete the frozen pilot: development wiring gate, confirmation, judge, analysis."""
from __future__ import annotations
import json
from pathlib import Path
import subprocess
import sys
import time

from .runner import OUT, ARMS, load_plan, collect_results, save


def command(args):
    print(json.dumps({'command': args, 'unix': time.time()}), flush=True)
    subprocess.run([sys.executable, '-u', '-m', *args], check=True)


def check_development(plan_path):
    plan, ph = load_plan(plan_path)
    results = collect_results(plan_path.parent, plan, ph)
    dev = [c for c in plan['cases'] if c['split'] == 'dev']
    changed, ij_changed, counts = [], [], {a: 0 for a in ARMS}
    for c in dev:
        for arm in ARMS:
            r = results[c['sample_id'], arm]
            counts[arm] += r['execution_status'] == 'success'
            if arm != 'A':
                visual = c['visuals'][arm]
                if not any(i.get('kind') == 'crop' for i in visual['images']):
                    raise ValueError('Development intervention contains no actual crop')
                if visual['actual_visual_tokens'] > c['budget_tokens']:
                    raise ValueError('Development intervention exceeds visual budget')
            if r['final_finish_reason'] is None:
                raise ValueError('Development request did not receive a model response')
        g = [(i['sha256'], i['page']) for i in c['visuals']['G']['images']]
        j = [(i['sha256'], i['page']) for i in c['visuals']['J']['images']]
        if g != j:
            changed.append(c['sample_id'])
        i = [(im['sha256'], im['page']) for im in c['visuals']['I']['images']]
        if i != j:
            ij_changed.append(c['sample_id'])
    if not changed:
        raise ValueError('G and J produced identical interventions throughout development')
    if len(ij_changed) < (len(dev)+1)//2:
        raise ValueError('I/J intervention gate failed on the fixed development cases')
    # This is a wiring gate, with no judge or answer-correctness comparison.
    # Existing terminal/format failures remain recorded outcomes.
    gate = dict(pass_wiring=True, plan_sha256=ph, dev_cases=len(dev),
                complete_requests=len(dev)*len(ARMS), terminal_success_counts=counts,
                G_J_distinct_cases=changed, I_J_distinct_cases=ij_changed,
                answer_correctness_used=False,
                calibration_scope='three development tables, independently frozen marked transcription')
    save(plan_path.parent / 'development_wiring_gate.json', gate)
    return gate


def main():
    plan_path = OUT / 'plan.json'
    state = dict(phase='starting', started_unix=time.time())
    save(OUT/'driver_state.json', state)
    try:
        command(['src.t032.runner', 'check', '--split', 'dev'])
        state['phase'] = 'development_generation'; save(OUT/'driver_state.json', state)
        command(['src.t032.runner', 'run', '--split', 'dev', '--workers', '2'])
        print(json.dumps(check_development(plan_path)), flush=True)
        state['phase'] = 'confirmation_generation'; save(OUT/'driver_state.json', state)
        command(['src.t032.runner', 'run', '--split', 'confirm', '--workers', '2'])
        plan, ph = load_plan(plan_path)
        found = collect_results(OUT, plan, ph)
        if len(found) != len(plan['cases'])*len(ARMS):
            raise ValueError('Frozen generation plan incomplete')
        save(OUT/'generation_complete.json', dict(completed=True, plan_sha256=ph,
            results=len(found), unix=time.time(), reason='frozen_T032_all_QA_completed'))
        state['phase'] = 'standing_judgment'; save(OUT/'driver_state.json', state)
        command(['src.t032.grade', 'grade', '--split', 'all', '--workers', '4'])
        state['phase'] = 'analysis'; save(OUT/'driver_state.json', state)
        command(['src.t032.analysis', '--split', 'confirm'])
        state.update(phase='completed', completed_unix=time.time())
        save(OUT/'driver_state.json', state)
    except BaseException as exc:
        state.update(phase='stopped_requires_inspection', error_type=type(exc).__name__,
                     error=str(exc), stopped_unix=time.time())
        save(OUT/'driver_state.json', state)
        subprocess.run([sys.executable, '-m', 'src.t032.runtime', 'stop'], check=False)
        raise


if __name__ == '__main__':
    main()
