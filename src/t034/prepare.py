"""Bind original QA pixels and freeze T034 before any new generation."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path

from src.t034.runner import ROOT, OUT, ART, ARMS, sha, rows, save, read_wire, digest

SOURCE = ROOT / 'research/results/T029_r2/arms/r1/s1c0p0'
MODEL = Path('/home/yzx/doct/artifacts/models/Qwen3.5-9B')


def prepare(output=OUT):
    from transformers import AutoImageProcessor
    from PIL import Image
    selection = json.loads((output / 'selection.json').read_text())
    private = {r['sample_id']: r['analysis_input'] for r in rows(ROOT / 'research/results/T029/cohort.jsonl')}
    requests = {r['sample_id']: r for r in rows(SOURCE / 'requests.jsonl') if r['event'] == 'end' and r['stage'] == 'qa'}
    processor = AutoImageProcessor.from_pretrained(str(MODEL), local_files_only=True)
    cases = []
    for item in selection['cases']:
        sid = item['sample_id']
        source_request = requests[sid]
        original = json.loads(read_wire(source_request['request_wire']))
        if digest(original) != source_request['request_sha256']:
            raise ValueError('Original QA payload hash mismatch')
        trace = json.loads(Path(item['source_trace_path']).read_text())
        images = [part for part in original['messages'][0]['content'] if part['type'] == 'image_url']
        if len(images) != len(item['pages_for_qa']):
            raise ValueError('Original QA pages/pixels mismatch')
        manifest = []
        for index, (page, part) in enumerate(zip(item['pages_for_qa'], images)):
            data = base64.b64decode(part['image_url']['url'].split(';base64,', 1)[1])
            path = ART / 'prepared' / sid / f'{index:02d}_page{page}.png'
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.read_bytes() != data:
                raise ValueError('Prepared original pixels changed')
            path.write_bytes(data)
            with Image.open(path) as image:
                width, height = image.size
            tokens = processor.get_number_of_image_patches(height, width) // int(processor.merge_size) ** 2
            manifest.append(dict(path=str(path), page=page, sha256=sha(path), width=width, height=height, visual_tokens=tokens))
        case = {key: item[key] for key in ('sample_id', 'dataset_index', 'split', 'group', 'input', 'pages_for_qa',
                                          'pdf_path', 'pdf_sha256', 'source_trace_path', 'source_trace_sha256')}
        case.update(seed=original['seed'], images=manifest, visual_tokens=sum(im['visual_tokens'] for im in manifest),
                    document_summary=trace.get('document_summary', ''), analysis_input=private[sid],
                    historical_score=item['evaluation_only']['historical_score'], prior_exposure=item['evaluation_only'],
                    source_request_sha256=source_request['request_sha256'],
                    source_request_wire=source_request['request_wire'])
        cases.append(case)
    prior_exists = (output/'prior_attempts.json').exists()
    plan = dict(experiment='T034', version=2 if prior_exists else 1, baseline_id='sd_docmemo_summary_v1', baseline_arm='s1c0p0', arms=list(ARMS), cases=cases,
                config=dict(endpoint='http://127.0.0.1:8034/v1', gpu_id=0, gpu_memory_utilization=.55, max_num_seqs=2,
                            gpu_limit_seconds=14400, model_path=str(MODEL), model='docmemo-model', reader_max_tokens=8192,
                            final_max_tokens=8192, native_thinking=False, temperature=.1, top_p=.001,
                            generation_hard_cap=len(cases)*4, authorized_qa_limit=len(cases)*4,
                            study_generation_hard_cap=256 if prior_exists else len(cases)*4,
                            authorized_judge_limit=len(cases)*3, judge_hard_cap=200,
                            judge=dict(model='gpt-6-luna', max_tokens=512, temperature=0, add_notanswerable=True)),
                primary_contrast='J-I', secondary_contrast='J-U', selector_kind='deterministic_constraint_matching_no_training',
                budget='Every arm: one identical shared reader + one common final; 2x8192 output ceiling, same original images in both stages.',
                selection_sha256=sha(output/'selection.json'), selection={k:v for k,v in selection.items() if k!='cases'})
    save(output / 'plan.json', plan)
    return dict(cases=len(cases), plan_sha256=sha(output/'plan.json'))


def freeze(output=OUT):
    plan = json.loads((output/'plan.json').read_text())
    sources = {str(p): sha(p) for p in sorted((ROOT/'src/t034').glob('*.py')) if p.name not in ('analysis.py', 'review.py')}
    for name in ('src/t032/runner.py', 'src/t032/runtime.py', 'src/t021_revision/response.py',
                 'research/protocols/T034_compositional_binding.md'):
        path=ROOT/name
        sources[str(path)]=sha(path)
    resources={str(output/'selection.json'):sha(output/'selection.json'),
               str(ROOT/'research/baselines/sd_docmemo_summary_v1.json'):sha(ROOT/'research/baselines/sd_docmemo_summary_v1.json'),
               str(SOURCE/'results.jsonl'):sha(SOURCE/'results.jsonl'),
               str(MODEL/'preprocessor_config.json'):sha(MODEL/'preprocessor_config.json')}
    if (output/'prior_attempts.json').exists():
        resources[str(output/'prior_attempts.json')]=sha(output/'prior_attempts.json')
    for c in plan['cases']:
        resources[c['source_trace_path']]=c['source_trace_sha256']
        resources[c['pdf_path']]=c['pdf_sha256']
        resources[c['source_request_wire']['path']]=c['source_request_wire']['stored_sha256']
    old_paths=['README.md','research/STATUS.md','research/USER_DIRECTIVES.md',
               'research/results/T029_r2/arms/r1/s1c0p0/results.jsonl',
               'research/baselines/sd_docmemo_summary_v1.json','evaluation/evaluate_responses.py']
    old={str(ROOT/n):sha(ROOT/n) for n in old_paths}
    # Docs are updated when reporting completion, scientific assets stay protected.
    save(output/'pre_experiment_snapshot.json',old)
    save(output/'freeze.json',dict(plan_sha256=sha(output/'plan.json'),sources=sources,resources=resources,
                                  requests_before_freeze=len(rows(output/'requests.jsonl')),images='per-image SHA256 in plan'))
    grading={str(ROOT/n):sha(ROOT/n) for n in ('src/t034/grade.py','src/t021/judge.py','src/t024/grade.py','src/t029/grade.py','evaluation/evaluate_responses.py')}
    save(output/'grading_freeze.json',dict(plan_sha256=sha(output/'plan.json'),sources=grading))
    return dict(plan_sha256=sha(output/'plan.json'),sources=len(sources),resources=len(resources))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','freeze'))
    parser.add_argument('--output',type=Path,default=OUT)
    args=parser.parse_args()
    print(json.dumps(prepare(args.output) if args.mode=='prepare' else freeze(args.output)))


if __name__=='__main__':
    main()
