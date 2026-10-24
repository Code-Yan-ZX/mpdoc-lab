"""CPU-only inventory, score-blind sampling, and T032 image preparation."""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import json
from pathlib import Path

from src.t032.runner import ROOT, OUT, ART, ARMS, digest, sha, rows, save, read_wire, encoded

SOURCE = ROOT / 'research/results/T029_r2/arms/r1/s1c0p0'
COHORT = ROOT / 'research/results/T029/cohort.jsonl'
MODEL = Path('/home/yzx/doct/artifacts/models/Qwen3.5-9B')
ANOMALIES = ROOT / 'research/results/T022/provenance/pdf_resource_audit.json'


def _extract_cached(job):
    item, output = job
    from src.t032.regions import extract_regions
    path = Path(output) / 'candidate_inventory' / (item['sample_id'] + '.json')
    if not path.exists():
        try:
            candidates = extract_regions(item['pdf_path'], item['pages_for_qa'], item['input']['question'])
            save(path, candidates)
        except Exception as exc:
            return dict(sample_id=item['sample_id'], error_type=type(exc).__name__)
    return dict(sample_id=item['sample_id'], cached=True)


def source_inventory(output, max_pages=8, regions=False, workers=1):
    """Selection observes metadata/navigation/physical layout, never old scores."""
    if regions:
        from src.t032 import regions as region_module
        if workers > 1:
            source_inventory(output, max_pages, False)
            source_items = json.loads((output / 'inventory_source.json').read_text())['cases']
            with ProcessPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_extract_cached, (item, output)) for item in source_items]
                for n, future in enumerate(as_completed(futures), 1):
                    result = future.result()
                    if n % 100 == 0 or result.get('error_type'):
                        print(json.dumps(dict(inventoried=n, **result)), flush=True)
    source_cases = {r['sample_id']: r for r in rows(COHORT)}
    anomaly_ids = {r['sample_id'] for r in json.loads(ANOMALIES.read_text())['affected_samples']}
    if len(anomaly_ids) != 19:
        raise ValueError('Known PDF anomaly identities changed')
    found = []
    excluded = Counter()
    for r in rows(SOURCE / 'results.jsonl'):
        sid = r['sample_id']
        c = source_cases[sid]
        pages = r.get('pages_for_qa', [])
        reason = None
        if sid in anomaly_ids:
            reason = 'known_pdf_identity_anomaly'
        elif c['group'] == 'unannotated':
            reason = 'unannotated_metadata'
        elif not pages:
            reason = 'no_actual_qa_pages'
        elif len(pages) > max_pages:
            reason = 'more_than_max_selected_pages'
        if reason:
            excluded[reason] += 1
            continue
        trace_path = Path(r['trace_path'])
        if sha(trace_path) != r['trace_sha256']:
            raise ValueError('Frozen source trace changed')
        trace = json.loads(trace_path.read_text())
        pdf = ROOT / 'data/MMLongBench/documents' / c['input']['doc_id']
        item = dict(sample_id=sid, dataset_index=r['dataset_index'], group=c['group'], input=c['input'],
                    pages_for_qa=pages, document_summary=trace.get('document_summary', ''),
                    seed=r['seed'], pdf_path=str(pdf), source_trace_path=str(trace_path),
                    source_trace_sha256=r['trace_sha256'])
        if regions:
            candidate_path = output / 'candidate_inventory' / (sid + '.json')
            if candidate_path.exists():
                candidates = json.loads(candidate_path.read_text())
            else:
                try:
                    candidates = region_module.extract_regions(str(pdf), pages, c['input']['question'])
                except Exception as exc:
                    excluded['layout_extraction_' + type(exc).__name__] += 1
                    continue
                save(candidate_path, candidates)
            # Metadata-only compatibility upgrade for caches extracted before
            # page_size was added to normalize relation distances by the full
            # source page. Candidate boxes, text and membership remain exact.
            if any('page_size' not in r for r in candidates['regions']):
                sizes = {p['page']: [p['width'], p['height']] for p in candidates['pages']}
                for region in candidates['regions']:
                    region['page_size'] = sizes[region['page']]
                candidates.pop('candidate_sha256', None)
                candidates['candidate_sha256'] = digest(candidates)
                save(candidate_path, candidates)
            if any(p.get('rotation', 0) for p in candidates['pages']):
                excluded['rotated_pdf_pages_unsupported'] += 1
                continue
            stats = candidates['stats']
            item.update(candidate_path=str(candidate_path), candidate_sha256=sha(candidate_path), region_stats=stats,
                        trigger=stats.get('n_nontrivial_groups', 0) > 0 and stats.get('n_table_groups', 0) + stats.get('n_figure_groups', 0) > 0)
        found.append(item)
    report = dict(source_results_sha256=sha(SOURCE / 'results.jsonl'), source_cohort_sha256=sha(COHORT),
                  max_selected_pages=max_pages, excluded=dict(excluded), eligible=len(found),
                  group_counts=dict(Counter(c['group'] for c in found)), documents=len({c['input']['doc_id'] for c in found}),
                  region_inventory=regions, trigger_counts=dict(Counter(c['group'] for c in found if c.get('trigger'))),
                  selection_uses_old_scores=False, selection_uses_answers_or_evidence_pages=False,
                  anomaly_index_sha256=sha(ANOMALIES), excluded_anomaly_ids=sorted(anomaly_ids))
    save(output / ('inventory_regions.json' if regions else 'inventory_source.json'), dict(report=report, cases=found))
    return report


def sample_cases(inventory, dev_count=8, confirm_count=80, seed=20261024):
    candidates = [c for c in inventory['cases'] if c.get('trigger')]
    if len(candidates) < dev_count + confirm_count:
        raise ValueError('Trigger population smaller than requested pilot')
    rank = lambda c: digest(dict(seed=seed, sample_id=c['sample_id']))
    candidates.sort(key=rank)
    # Draw from a fixed metadata-balanced order while taking distinct PDFs
    # first. No old prediction, correctness or evidence annotation is read.
    def choose(pool, quotas):
        out, used = [], set()
        for distinct in (True, False):
            for group, quota in quotas.items():
                need = quota - sum(c['group'] == group for c in out)
                for c in pool:
                    if need <= 0:
                        break
                    if c['group'] != group or c in out or (distinct and c['input']['doc_id'] in used):
                        continue
                    out.append(c)
                    used.add(c['input']['doc_id'])
                    need -= 1
        target = sum(quotas.values())
        for distinct in (True, False):
            for c in pool:
                if len(out) >= target:
                    break
                if c in out or (distinct and c['input']['doc_id'] in used):
                    continue
                out.append(c)
                used.add(c['input']['doc_id'])
        if len(out) != target:
            raise ValueError('Insufficient pool after document isolation')
        return out
    dev_quota = {'multi': dev_count * 3 // 8, 'single': dev_count * 3 // 8}
    dev_quota['NA'] = dev_count - sum(dev_quota.values())
    dev = choose(candidates, dev_quota)
    dev_docs = {c['input']['doc_id'] for c in dev}
    confirm_pool = [c for c in candidates if c['input']['doc_id'] not in dev_docs]
    confirm_quota = {'multi': confirm_count // 2, 'single': confirm_count // 4}
    confirm_quota['NA'] = confirm_count - sum(confirm_quota.values())
    confirm = choose(confirm_pool, confirm_quota)
    selected = [dict(c, split=split) for split, group in [('dev', dev), ('confirm', confirm)] for c in group]
    return dict(selection_seed=seed, requested_quotas=dict(dev=dev_quota, confirm=confirm_quota),
                realized_quotas={split: dict(Counter(c['group'] for c in selected if c['split'] == split)) for split in ('dev', 'confirm')},
                document_counts={split: len({c['input']['doc_id'] for c in selected if c['split'] == split}) for split in ('dev', 'confirm')},
                cases=selected)


def image_cost(processor, path):
    from PIL import Image
    with Image.open(path) as image:
        width, height = image.size
        patches = processor.get_number_of_image_patches(height, width)
    merge = int(processor.merge_size)
    if patches % (merge * merge):
        raise ValueError('Fractional merged visual token count')
    return dict(width=width, height=height, actual_visual_tokens=patches // (merge * merge),
                token_estimator='Qwen2VLImageProcessor.get_number_of_image_patches/merge_size**2',
                processor_config_sha256=sha(MODEL / 'preprocessor_config.json'))


def prepare_selected(output, selection_path, budget=8192, thumbnail_tokens=196, endpoint='http://127.0.0.1:8032/v1', readability_model=None, version=1):
    from transformers import AutoImageProcessor
    from src.t032 import regions
    processor = AutoImageProcessor.from_pretrained(str(MODEL), local_files_only=True)
    from src.t032.readability import get_readability_model
    learned = get_readability_model(readability_model) if readability_model else None
    selection = json.loads(Path(selection_path).read_text())
    private = {r['sample_id']: r['analysis_input'] for r in rows(COHORT)}
    qa_requests = {r['sample_id']: r for r in rows(SOURCE / 'requests.jsonl') if r['event'] == 'end' and r['stage'] == 'qa'}
    prepared = []
    for item in selection['cases']:
        c = copy.deepcopy(item)
        sid = c['sample_id']
        req = qa_requests[sid]
        original = json.loads(read_wire(req['request_wire']))
        if digest(original) != req['request_sha256']:
            raise ValueError('Source QA request payload digest differs')
        if original['seed'] != c['seed']:
            raise ValueError('Source seed differs')
        template = copy.deepcopy(original)
        content = original['messages'][0]['content']
        template['messages'][0]['content'] = [part for part in content if part['type'] != 'image_url']
        images = [part for part in content if part['type'] == 'image_url']
        if len(images) != len(c['pages_for_qa']):
            raise ValueError('Source image/page alignment differs')
        root = ART / ('prepared' if version == 1 else f'prepared_v{version}') / sid
        aimages = []
        for i, (page, part) in enumerate(zip(c['pages_for_qa'], images)):
            image_path = root / 'A' / f'{i:02d}_page{page}.png'
            image_path.parent.mkdir(parents=True, exist_ok=True)
            data = base64.b64decode(part['image_url']['url'].split(';base64,', 1)[1])
            image_path.write_bytes(data)
            aimages.append(dict(path=str(image_path), page=page, kind='original_page', sha256=sha(image_path), **image_cost(processor, image_path)))
        total = sum(im['actual_visual_tokens'] for im in aimages)
        c.update(qa_payload_template=template, source_request_sha256=req['request_sha256'],
                 source_request_wire=req['request_wire'], analysis_input=private[sid],
                 budget_tokens=min(budget, total), visuals={})
        c['visuals']['A'] = dict(images=aimages, image_paths=[im['path'] for im in aimages], actual_visual_tokens=total, status='original_request_images')
        candidates = json.loads(Path(c['candidate_path']).read_text())
        if sha(c['candidate_path']) != c['candidate_sha256']:
            raise ValueError('Selected region candidates changed')
        for arm in ARMS[1:]:
            allocation = regions.allocate_visuals(candidates, arm, c['budget_tokens'], thumbnail_tokens=thumbnail_tokens, readability_model=learned)
            bundle = regions.render_plan(c['pdf_path'], allocation, root / arm)
            outimages = []
            for im in bundle['images']:
                value = dict(im)
                path = Path(im.get('path', im.get('image_path')))
                value.update(path=str(path), sha256=sha(path), **image_cost(processor, path))
                if value.get('bbox_normalized') is None and (value.get('source_bbox') is not None or value.get('bbox') is not None):
                    # Region implementation should provide physical page size;
                    # use the PDF directly if not present in its manifest.
                    import fitz
                    with fitz.open(c['pdf_path']) as pdf:
                        rect = pdf[int(value['page']) - 1].rect
                    x0, y0, x1, y1 = value.get('source_bbox', value.get('bbox'))
                    value['bbox_normalized'] = [x0 / rect.width, y0 / rect.height, x1 / rect.width, y1 / rect.height]
                outimages.append(value)
            actual = sum(im['actual_visual_tokens'] for im in outimages)
            if actual > c['budget_tokens']:
                raise ValueError(f'Actual processor budget exceeded: {sid}/{arm}: {actual}>{c["budget_tokens"]}')
            bundle.update(images=outimages, actual_visual_tokens=actual, token_budget=c['budget_tokens'],
                          budget_residual=c['budget_tokens'] - actual, candidate_sha256=c['candidate_sha256'])
            c['visuals'][arm] = bundle
            save(root / arm / 'manifest.json', bundle)
        # Assert the control has byte-identical payload to the historical QA,
        # proving that all summary/page/seed/sampling details remain intact.
        from src.t032.runner import build_request
        if encoded(build_request(c, 'A', {})) != encoded(original):
            raise ValueError('A does not reproduce the exact original request bytes')
        prepared.append(c)
        print(json.dumps(dict(sample_id=sid, split=c['split'], pages=len(c['pages_for_qa']), budget=c['budget_tokens'],
                              tokens={a: c['visuals'][a]['actual_visual_tokens'] for a in ARMS})), flush=True)
    plan = dict(experiment='T032', version=version, baseline_id='sd_docmemo_summary_v1', baseline_arm='s1c0p0', arms=list(ARMS), cases=prepared,
                config=dict(endpoint=endpoint, model='docmemo-model', model_path=str(MODEL), native_thinking=False,
                            temperature=0.1, top_p=0.001, max_tokens=16384, output_parser='t021_terminal_v2',
                            image_token_budget=budget, thumbnail_tokens=thumbnail_tokens,
                            readability_model_path=str(readability_model) if readability_model else None,
                            readability_model_sha256=sha(readability_model) if readability_model else None,
                            judge=dict(model='gpt-6-luna', max_tokens=512, temperature=0, add_notanswerable=True)),
                selection={k: v for k, v in selection.items() if k != 'cases'}, selection_sha256=sha(selection_path),
                scope='same frozen navigation pages and overview; QA-only visual allocation pilot',
                primary_contrasts=['J-I', 'J-G'], reference_contrasts=['J-A'])
    save(output / 'plan.json', plan)
    return dict(prepared=len(prepared), plan_sha256=sha(output / 'plan.json'), automatic_freeze=False)


def freeze_plan(output):
    plan_path = output / 'plan.json'
    plan = json.loads(plan_path.read_text())
    modules = ['runner.py', 'prepare.py', 'regions.py', 'calibrate.py', 'readability.py', 'runtime.py', 'drive.py']
    if (ROOT / 'src/t032/calibration_marked.py').exists():
        modules.append('calibration_marked.py')
    sources = {str(ROOT / 'src/t032' / name): sha(ROOT / 'src/t032' / name) for name in modules}
    for name in ['src/t021_revision/response.py', 'prompts/doc_qa_prompt.txt', 'research/protocols/T032_relation_budget_pilot.md']:
        sources[str(ROOT / name)] = sha(ROOT / name)
    repair_protocol = ROOT / 'research/protocols/T032_calibration_interface_repair.md'
    if repair_protocol.exists():
        sources[str(repair_protocol)] = sha(repair_protocol)
    domain_protocol = ROOT / 'research/protocols/T032_readability_domain.md'
    if domain_protocol.exists():
        sources[str(domain_protocol)] = sha(domain_protocol)
    for protocol in (ROOT / 'research/protocols').glob('T032*.md'):
        sources[str(protocol)] = sha(protocol)
    prior_helper = ROOT / 'src/t032/prior_costs.py'
    if prior_helper.exists():
        sources[str(prior_helper)] = sha(prior_helper)
    resources = {str(MODEL / 'preprocessor_config.json'): sha(MODEL / 'preprocessor_config.json'),
                 str(output / 'selection.json'): sha(output / 'selection.json'),
                 str(ROOT / 'research/baselines/sd_docmemo_summary_v1.json'): sha(ROOT / 'research/baselines/sd_docmemo_summary_v1.json'),
                 str(SOURCE / 'results.jsonl'): sha(SOURCE / 'results.jsonl'), str(COHORT): sha(COHORT)}
    for c in plan['cases']:
        for name in [c['pdf_path'], c['candidate_path'], c['source_trace_path']]:
            resources[name] = sha(name)
        resources[c['source_request_wire']['path']] = c['source_request_wire']['stored_sha256']
    if plan['config'].get('readability_model_path'):
        name = plan['config']['readability_model_path']
        resources[name] = sha(name)
        descriptor = json.loads(Path(name).read_text())
        if descriptor.get('source_model_path'):
            base = descriptor['source_model_path']
            if sha(base) != descriptor['source_model_sha256']:
                raise ValueError('Readability descriptor source model changed')
            resources[base] = sha(base)
    for stage in output.glob('calibration*'):
        if stage.is_dir():
            for path in list(stage.glob('*.jsonl')) + list(stage.glob('freeze.json')):
                resources[str(path)] = sha(path)
    probe = output / 'dev_budget_probe.json'
    if probe.exists():
        resources[str(probe)] = sha(probe)
    prior = output / 'prior_attempts.json'
    if prior.exists():
        resources[str(prior)] = sha(prior)
    freeze = dict(plan_sha256=sha(plan_path), sources=sources, resources=resources,
                  image_binding='per-image SHA256 in frozen plan; validated before generation',
                  new_qa_requests_before_freeze=0, freeze_scope='formal QA plan; calibration has its own earlier stage journal')
    if prior.exists():
        freeze['prior_physical_qa_requests'] = sum(item['physical_qa_starts'] for item in json.loads(prior.read_text())['attempts'])
    save(output / 'freeze.json', freeze)
    gsources = dict(sources)
    for name in ['src/t032/grade.py', 'src/t032/analysis.py', 'src/t032/audit_completed.py', 'src/t021/judge.py', 'src/t024/grade.py', 'src/t029/grade.py', 'evaluation/evaluate_responses.py']:
        gsources[str(ROOT / name)] = sha(ROOT / name)
    save(output / 'grading_freeze.json', dict(plan_sha256=sha(plan_path), sources=gsources))
    return dict(plan_sha256=sha(plan_path), freeze_sha256=sha(output / 'freeze.json'), sources=len(sources), resources=len(resources))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=('inventory', 'select', 'prepare', 'freeze'))
    p.add_argument('--output', type=Path, default=OUT)
    p.add_argument('--regions', action='store_true')
    p.add_argument('--max-pages', type=int, default=8)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--dev', type=int, default=8)
    p.add_argument('--confirm', type=int, default=80)
    p.add_argument('--seed', type=int, default=20261024)
    p.add_argument('--budget', type=int, default=8192)
    p.add_argument('--version', type=int, default=1)
    p.add_argument('--thumbnail-tokens', type=int, default=196)
    p.add_argument('--endpoint', default='http://127.0.0.1:8032/v1')
    p.add_argument('--readability-model', type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    if a.mode == 'inventory':
        result = source_inventory(a.output, a.max_pages, a.regions, a.workers)
    elif a.mode == 'select':
        inv = json.loads((a.output / 'inventory_regions.json').read_text())
        result = sample_cases(inv, a.dev, a.confirm, a.seed)
        result['inventory_sha256'] = sha(a.output / 'inventory_regions.json')
        save(a.output / 'selection.json', result)
        for split in ('dev', 'confirm'):
            cohort = [dict(c, selected_pages=c['pages_for_qa']) for c in result['cases'] if c['split'] == split]
            (a.output / f'{split}_cohort.jsonl').write_bytes(b''.join(encoded(c) + b'\n' for c in cohort))
        result = {k: v for k, v in result.items() if k != 'cases'}
    elif a.mode == 'prepare':
        if a.version < 1:
            raise ValueError('Preparation version must be positive')
        result = prepare_selected(a.output, a.output / 'selection.json', a.budget, a.thumbnail_tokens, a.endpoint, a.readability_model, a.version)
    else:
        result = freeze_plan(a.output)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
