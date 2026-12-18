"""Reproducible synthetic CPU audit. No QA, model, GPU, or API execution.

Run from any directory with python3. All fabricated cases, answers, journals,
labels and analyzer outputs live in TemporaryDirectory; only this audit's
receipt is saved beside the script. It never analyzes the production cohort.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import ast
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from src.t063 import analyze as a, judge
from src.t063.common import digest, encoded, save, sha


def jsonl(path, values):
    path.write_bytes(b''.join(encoded(v) + b'\n' for v in values))


def fixture(root, scenario):
    out, art = root / 'out', root / 'art'
    out.mkdir()
    art.mkdir()
    public, truth = [], []
    for i in range(14):
        split, sid = ('smoke' if i < 2 else 'formal'), f's{i:02d}'
        case = dict(sample_id=sid, split=split, doc_id=f'd{i}', pdf_sha256=digest(i),
                    question=f'synthetic question {i}', n_pages=2, selected_pages=[1, 2])
        public.append(case)
        truth.append(dict(sample_id=sid, split=split, doc_id=case['doc_id'], pdf_sha256=case['pdf_sha256'],
                          input=dict(doc_id=case['doc_id'], question=case['question'], answer='synthetic answer', evidence_pages=[1])))
    pub, private = root / 'public.jsonl', root / 'private.jsonl'
    jsonl(pub, public)
    jsonl(private, truth)
    plan = dict(experiment='T063', arms=list(a.ARMS), public_cases_path=str(pub), truth_path=str(private),
                manifest={str(pub): sha(pub)}, private_manifest={str(private): sha(private)},
                max_judge_requests=100, judge_deadline_unix=time.time() + 60,
                judge_contract=judge.standing.CONTRACT, limits={'workers': 2})
    path = out / 'plan.json'
    save(path, plan)
    ph, generated = sha(path), []
    if scenario != 'empty':
        for case in public:
            if scenario == 'stop' and case['split'] == 'formal':
                continue
            for arm in a.ARMS:
                unknown = scenario == 'unknown' and case['sample_id'] == 's02' and arm == 'insight'
                generated.append(dict(sample_id=case['sample_id'], arm=arm, split=case['split'],
                    doc_id=case['doc_id'], pdf_sha256=case['pdf_sha256'], case_sha256=digest(case), plan_sha256=ph,
                    predicted_answer='', execution_status='failed', outcome_known=not unknown,
                    known_execution_failure=not unknown, physical_request_ids=[], seconds=.01))
        jsonl(out / 'results.jsonl', generated)
        save(out / 'interface_gate.json', dict(plan_sha256=ph, passed=scenario != 'stop'))
        phases = [dict(plan_sha256=ph, arm=arm, split=split, seconds=.1,
                       started_unix=1, finished_unix=1.1, exit_code=0, released=True)
                  for split in ('smoke', 'formal') if split == 'smoke' or scenario != 'stop' for arm in a.ARMS]
        jsonl(out / 'phase_receipts.jsonl', phases)
        jsonl(out / 'case_attempts.jsonl', [dict(sample_id=r['sample_id'], arm=r['arm'],
              split=r['split'], plan_sha256=ph, case_sha256=r['case_sha256'], started_unix=1) for r in generated])

        def prohibited_client():
            raise AssertionError('Synthetic known-failure/unknown fixtures must never create an API client')

        # Only known-failure zero overlays and unknown null labels are created.
        # No evaluator request, real answer judgment or API call takes place.
        judged = judge.grade(path, out=out, art=art, client_factory=prohibited_client)
        assert judged['physical_judge_requests'] == 0
    return out, art, path


def main():
    checks = []
    production = ROOT / 'research/results/T063'
    targets = [production / name for name in ('summary.json', 'paired.csv', 'decision.json')]
    before = {str(p): sha(p) if p.exists() else None for p in targets}
    for scenario in ('empty', 'stop', 'complete', 'unknown'):
        with TemporaryDirectory(prefix='t063_synthetic_analyze_') as temporary:
            out, art, plan = fixture(Path(temporary), scenario)
            result = a.analyze(plan, out=out, art=art)
            with (out / 'paired.csv').open() as stream:
                assert len(list(csv.DictReader(stream))) == 14
            formal = result['formal']
            expected = 0 if scenario in ('empty', 'stop') else 12
            assert all(x['expected_cases'] == expected for x in formal['arms'].values())
            if scenario == 'empty':
                assert result['status'] == 'INCOMPLETE' and formal['arms']['base']['accuracy'] is None
            elif scenario == 'stop':
                assert result['status'] == 'STOPPED_AT_INTERFACE' and formal['evaluation_status'] == 'NOT_EVALUATED'
                assert formal['insight_minus_base']['expected_pairs'] == 0
                assert formal['arms']['base']['missing_generation_ids'] == []
                assert formal['arms']['base']['known_execution_failures'] == 0
            elif scenario == 'complete':
                assert result['status'] == 'COMPLETE' and formal['arms']['base']['accuracy'] == 0
                assert formal['arms']['base']['known_execution_failures'] == 12
                assert formal['insight_minus_base']['pdf_paired_bootstrap_95ci_pp'] == [0, 0]
                assert result['case_attempts']['starts'] == 28
            else:
                assert result['status'] == 'INCOMPLETE' and formal['arms']['insight']['accuracy'] is None
                assert formal['arms']['insight']['unknown_generations'] == 1
                assert formal['arms']['insight']['known_execution_failures'] == 11
                assert formal['insight_minus_base']['net_correct'] is None
                assert formal['insight_minus_base']['pdf_paired_bootstrap_95ci_pp'] is None
            checks.append(dict(check='synthetic_' + scenario, status='PASS', analyzer_status=result['status']))

    with TemporaryDirectory(prefix='t063_synthetic_tokens_') as temporary:
        path = Path(temporary) / 'raw.json'
        save(path, dict(request_id=1, backend_request_id='vllm-backend-id-999',
                        prompt_token_ids=[12, 13, 14], output={'token_ids': [3, 4]}))
        spec = dict(path=str(path), sha256=sha(path), bytes=path.stat().st_size)
        request_specs, payloads = [], []
        for rid, prompt, images in [(1, [12, 13, 14], ['synthetic image A', 'synthetic image B']),
                                    (2, [21, 22, 23, 24], ['synthetic image C', 'synthetic image D', 'synthetic image E'])]:
            request_path = Path(temporary) / f'request_{rid}.json'
            payload = dict(prompt_token_ids=prompt, images=images)
            save(request_path, payload)
            payloads.append(payload)
            request_specs.append(dict(path=str(request_path), sha256=sha(request_path), bytes=request_path.stat().st_size))
        events = [dict(event='start', request_id=1, plan_sha256='p', images=2, prompt_tokens=3,
                       request=request_specs[0], payload_sha256=digest(payloads[0])),
                  dict(event='end', request_id=1, plan_sha256='p', outcome='received', response=spec,
                       usage=dict(prompt_tokens=3, completion_tokens=2), seconds=.5),
                  dict(event='start', request_id=2, plan_sha256='p', images=3, prompt_tokens=4,
                       request=request_specs[1], payload_sha256=digest(payloads[1]))]
        starts, ends = a.request_ledger(events, 'p', native=True)
        cost = a.generation_cost(starts, ends)
        assert cost['prompt_tokens'] == dict(total=None, known_subtotal=3, known=1, unknown=1)
        assert cost['image_exposures']['total'] == 5 and cost['pending_request_ids'] == [2]
        broken = deepcopy(events)
        broken[1]['usage']['prompt_tokens'] = 4
        try:
            a.request_ledger(broken, 'p', native=True)
        except ValueError:
            pass
        else:
            raise AssertionError('Actual-token mismatch accepted')
        checks.append(dict(check='physical_integer_id_distinct_from_backend_string_id_actual_tokens_pending_null_tamper_rejected', status='PASS'))

    pairs = [dict(pdf_sha256=str(i), base_score=b, insight_score=x)
             for i, (b, x) in enumerate([(0, 1), (1, 0), (1, 1), (0, 1)])]
    x = a.comparison(pairs, report_interval=True)
    assert x == a.comparison(pairs, report_interval=True)
    assert x['wins'] == 2 and x['losses'] == 1 and x['delta_pp'] == 25
    assert x['bootstrap'] == dict(draws=10000, seed=63019, unit='physical PDF', method='paired percentile')
    pairs[0]['insight_score'] = None
    assert a.comparison(pairs, report_interval=True)['delta_pp'] is None
    checks.append(dict(check='synthetic_paired_pdf_bootstrap_reproducible_unknown_effect_null', status='PASS'))

    result = dict(seconds=1, metrics={'tool_calls': .2}, extra_fields={'turn_trace': [{'tool_call_traces': [
        {'name': 'image_zoom_in_tool', 'ok': True, 'new_presented_images': 1},
        {'name': 'image_zoom_in_tool', 'ok': False}]}], 'initial_prompt_shrink_count': 2},
        presented_image_refs=[dict(kind='region_crop', source_original_img_idx=0, bbox_on_original=[0, 0, 10, 20], parent_presented_img_idx=0),
                              dict(kind='region_crop', source_original_img_idx=0, bbox_on_original=[0, 0, 10, 20], parent_presented_img_idx=2)],
        actual_initial_rescale=.125)
    mechanism = a.case_mechanism(result, dict(n_pages=2, selected_pages=[1, 2]))
    assert mechanism['executed_crop_images'] == 1 and mechanism['exact_repeat_crops'] == 1
    assert mechanism['recursive_crops'] == 1 and mechanism['actual_initial_rescale'] == .125
    assert mechanism['initial_prompt_shrink_count'] == 2
    checks.append(dict(check='synthetic_crop_repeat_recursive_page_mapping_and_initial_shrink', status='PASS'))

    old = (ROOT / 'src/t062/judge.py').read_text().replace('T062', 'T063').replace('dedup/static/dynamic', 'base/insight')
    new = (ROOT / 'src/t063/judge.py').read_text()
    functions = lambda text: {node.name: ast.dump(node, include_attributes=False) for node in ast.parse(text).body
                              if isinstance(node, (ast.ClassDef, ast.FunctionDef))}
    previous, current = functions(old), functions(new)
    assert previous.keys() == current.keys()
    changed = [name for name in previous if previous[name] != current[name]]
    assert changed == ['grade']
    checks.append(dict(check='standing_t062_function_ast_comparison', status='PASS', changed_functions=changed,
                       change='grade executor workers fixed 1 to frozen limits.workers (default 4), and expected pairs limited to smoke after matching failed interface gate; evaluator contract/functions unchanged'))

    assert before == {str(p): sha(p) if p.exists() else None for p in targets}
    assert 'vllm' not in sys.modules and 'torch' not in sys.modules and 'openai' not in sys.modules
    sources = ['src/t063/analyze.py', 'src/t063/judge.py', 'src/t062/judge.py', 'src/t053/judge.py',
               'evaluation/evaluate_responses.py', str(Path(__file__).resolve().relative_to(ROOT))]
    receipt = dict(experiment='T063', status='PASS', synthetic_only=True,
                   utc=datetime.now(timezone.utc).isoformat(), qa_executions=0, gpu_executions=0,
                   api_requests=0, model_imports=0, production_analysis_outputs_changed=False,
                   checks=checks, standing_contract=judge.standing.CONTRACT,
                   source_sha256={name: sha(ROOT / name) for name in sources})
    save(Path(__file__).with_suffix('.json'), receipt)
    print('PASS: ' + str(len(checks)) + ' synthetic CPU checks; 0 QA / GPU / API calls')


if __name__ == '__main__':
    main()
