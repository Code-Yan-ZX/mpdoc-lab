"""T057 staged generation and CPU-only standing scoring; explicit CLI execution."""
import argparse
import asyncio
import base64
import contextlib
import fcntl
import json
from io import BytesIO
from pathlib import Path
import time

from src.t021_revision.response import extract_final
from src.t057.common import ART, OUT, PLAN, append, digest, encoded, load_plan, public_cases, rows, save, sha
from src.t057.transport import Abort, KnownFailure, Recorder, ready_identity, replay_events

QA_PROMPT = '''Answer the question using only the supplied document page images and extracted evidence.
Question: {question}
This is a single reading call. Return exactly one terminal tag:
<answer>your concise answer</answer>
or, if the supplied evidence is insufficient,
<not_answerable>Not answerable</not_answerable>.
Preserve the question's entity, year, scope and requested units.
Do not request navigation or more pages. Do not output scratchpad or analysis tags.
'''


def extraction_config(plan):
    from src.t057.extractor import ExtractorConfig
    s = plan['services']
    return ExtractorConfig(extractor_endpoint=f"http://127.0.0.1:{s['extractor']['port']}/v1/chat/completions",
                           extractor_model=s['extractor']['model_alias'],
                           mineru_endpoint=f"http://127.0.0.1:{s['mineru']['port']}/v1/chat/completions",
                           mineru_model=s['mineru']['model_alias'], **plan['extractor'])


def bind(plan, ph, role):
    identity = ready_identity(dict(plan, _sha256=ph), role)
    path = OUT / 'services' / role / 'bound.json'
    value = dict(plan_sha256=ph, service_identity=identity)
    if path.exists():
        if json.loads(path.read_text())['service_identity'] != identity:
            raise Abort('Phase bound to another service identity')
    else: save(path, dict(value, unix=time.time()))


def extract(split):
    from src.t057.extractor import extract_page, prepare_evidence_context
    plan, ph, _ = load_plan()
    replay_events(ph)
    for role in ('extractor', 'mineru'): bind(plan, ph, role)
    cfg = extraction_config(plan)
    destination = OUT / 'extractions.jsonl'
    prior = {r['sample_id']: r for r in rows(destination)}
    for case in public_cases(plan):
        if case['split'] != split or case['sample_id'] in prior: continue
        packet = json.loads(Path(case['packet_path']).read_text())
        rec = Recorder(plan, ph, case, 'X')
        pages = []
        context, failure = None, None
        try:
            for pg in packet['pages']:
                page = extract_page(sample_id=case['sample_id'], page_id=pg['page'],
                    question=case['input']['question'], image_path=pg['image'],
                    work_dir=str(ART / 'extracted' / case['sample_id'] / f"page{pg['page']:04d}"),
                    config=cfg, recorder=rec, execute=True)
                pages.append(page)
                print(json.dumps(dict(extracted=case['sample_id'], page=pg['page'], status=page['status'],
                                      elements=len(page['elements']), episodes=page['episodes'])), flush=True)
            usable = [p for p in pages if p['status'] == 'success']
            context = prepare_evidence_context(sample_id=case['sample_id'], pages=usable,
                work_dir=str(ART / 'extracted' / case['sample_id'] / 'context'), config=cfg, recorder=rec, execute=True)
        except KnownFailure as exc:
            failure = str(exc)
        path = ART / 'extracted' / case['sample_id'] / 'context' / 'result.json'
        unfinished = [p['page'] for p in packet['pages'] if p['page'] not in {x['page_id'] for x in pages}]
        attempted = [p for p in unfinished if (ART / 'extracted' / case['sample_id'] / f'page{p:04d}' / 'started.json').exists()]
        result = dict(sample_id=case['sample_id'], split=split, plan_sha256=ph,
                      pdf_sha256=case['pdf_sha256'], execution_status='failed' if failure else 'success',
                      known_failure=failure, context=dict(path=str(path), sha256=sha(path)) if context else None,
                      page_results=[dict(page=p['page_id'], status=p['status'], empty=p['empty_evidence'],
                                         elements=len(p['elements']), episodes=p['episodes'],
                                         parse_status=p.get('parse_status'), parse_defaulted_empty=p.get('parse_defaulted_empty', False))
                                    for p in pages],
                      failed_pages=[p['page_id'] for p in pages if p['status'] != 'success'],
                      unrun_pages=unfinished, uncompleted_pages=unfinished,
                      attempted_failed_pages=attempted,
                      never_started_pages=[p for p in unfinished if p not in attempted],
                      evidence_pages=context['evidence_pages'] if context else [],
                      element_count=context['element_count'] if context else 0,
                      image_count=context['image_count'] if context else 0, cost=rec.summary(), unix=time.time())
        append(destination, result)
    if split == 'interface':
        selected = [r for r in rows(destination) if r['split'] == split]
        _, ends = replay_events(ph)
        actual_ocr = sum(e['role'] == 'mineru' for e in ends.values())
        defaults = sum(p['parse_defaulted_empty'] for r in selected for p in r['page_results'])
        passed = (len(selected) == 2 and all(r['execution_status'] == 'success' for r in selected)
                  and not any(r['failed_pages'] for r in selected)
                  and defaults == 0 and actual_ocr > 0)
        save(OUT / 'extractor_smoke_gate.json', dict(plan_sha256=ph, passed=passed,
             completed_interface=len(selected), actual_mineru_http=actual_ocr, parse_defaulted_empty_pages=defaults,
             correctness_used=False, unix=time.time()))
        if not passed: raise Abort('Extractor interface/tool gate failed; formal extraction unrun')


def reader_payload(case, arm, plan):
    packet = json.loads(Path(case['packet_path']).read_text())
    if arm == 'A':
        text = Path(packet['baseline_text']['path']).read_text()
        content = [dict(type='text', text='Complete cached native PDF text and MinerU page text (may be incomplete):\n' + text)]
        for pg in packet['pages']:
            content.append(dict(type='text', text=f"Physical PDF page {pg['page']}"))
            # Match the author's RAG full-page encoder byte for byte: maximum
            # pixel AREA, BICUBIC resize, PNG. A longest-edge thumbnail would
            # give A a different full-page resolution from B.
            from PIL import Image
            with Image.open(pg['image']) as image:
                w, h = image.size
                if w * h > 1024 * 1024:
                    scale = ((1024 * 1024) / (w * h)) ** .5
                    image = image.resize((int(w * scale), int(h * scale)), Image.Resampling.BICUBIC)
                buffer = BytesIO(); image.save(buffer, format='PNG')
            content.append(dict(type='image_url', image_url=dict(url='data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode())))
        info = dict(pages=case['pages'], element_count=0, failed_extraction_pages=[], source='fixed_top5_full_page_plus_cached_ocr')
    else:
        row = next(r for r in rows(OUT / 'extractions.jsonl') if r['sample_id'] == case['sample_id'])
        if row['execution_status'] != 'success':
            raise KnownFailure('Known upstream extraction failure: ' + str(row.get('known_failure')))
        p = Path(row['context']['path'])
        if sha(p) != row['context']['sha256']: raise Abort('Frozen derived evidence context changed')
        context = json.loads(p.read_text())
        content = context['content']
        info = dict(pages=row['evidence_pages'], element_count=row['element_count'],
                    failed_extraction_pages=row['failed_pages'], source='author_evidence_plus_live_ocr', context=row['context'])
    content = list(content) + [dict(type='text', text=QA_PROMPT.format(question=case['input']['question']))]
    payload = dict(plan['reader_generation'], messages=[dict(role='user', content=content)], seed=case['seed'])
    return payload, info


async def read(split, arms):
    plan, ph, _ = load_plan(); replay_events(ph); bind(plan, ph, 'reader')
    if not set(arms) <= {'A', 'B', 'L'}: raise ValueError('Unknown reading arm')
    for case in public_cases(plan):
        if case['split'] != split: continue
        for arm in sorted(arms, key=lambda a: digest(['T057-arm-order-v1', case['sample_id'], a])):
            path = OUT / 'arms' / arm / 'results.jsonl'
            existing = rows(path)
            if any(r['sample_id'] == case['sample_id'] for r in existing): continue
            if any(r['plan_sha256'] != ph for r in existing): raise Abort('Foreign reading result')
            started = OUT / 'arms' / arm / 'samples.jsonl'
            if any(r['sample_id'] == case['sample_id'] and r['event'] == 'start' for r in rows(started)):
                raise Abort('Unfinished sample requires explicit audited recovery')
            append(started, dict(event='start', sample_id=case['sample_id'], plan_sha256=ph, unix=time.time()))
            rec = Recorder(plan, ph, case, arm)
            try:
                if arm == 'L':
                    from src.t045.doclens_adapter import run
                    result = await run(case, dict(doclens=plan['doclens'], seed=case['seed']), rec)
                else:
                    payload, info = reader_payload(case, arm, plan)
                    from src.t053.judge import write_bytes
                    payload_spec = write_bytes(ART / 'reader_inputs' / case['sample_id'] / (arm+'.json.gz'),
                                              __import__('gzip').compress(encoded(payload), mtime=0))
                    body = await rec.complete(payload, stage='qa')
                    choice = body['choices'][0]; raw = choice['message'].get('content') or ''
                    parsed = extract_final(raw, finish_reason=choice.get('finish_reason'))
                    result = dict(predicted_answer=parsed.get('answer', '') if parsed['status'] == 'success' else '',
                                  execution_status='success' if parsed['status'] == 'success' else 'failed',
                                  raw_final_response=raw, final_finish_reason=choice.get('finish_reason'),
                                  final_extraction=parsed, pages_for_qa=info['pages'], info=info,
                                  frozen_derived_input=payload_spec, payload_sha256=digest(payload))
            except KnownFailure as exc:
                result = dict(predicted_answer='', execution_status='failed', raw_final_response='',
                              final_extraction=dict(status='known_method_failure', reason=str(exc)),
                              known_failure=str(exc), pages_for_qa=[])
            result.update(sample_id=case['sample_id'], input=case['input'], arm=arm, split=split,
                          plan_sha256=ph, pdf_sha256=case['pdf_sha256'], seed=case['seed'],
                          outcome_known=True, cost=rec.summary(), unix=time.time())
            append(path, result)
            append(started, dict(event='end', sample_id=case['sample_id'], plan_sha256=ph,
                                 result_sha256=digest(result), unix=time.time()))
            print(json.dumps(dict(generated=case['sample_id'], arm=arm, split=split,
                                  execution_status=result['execution_status'], physical=rec.summary()['physical_requests'])), flush=True)


def grade():
    from src.t053 import judge as standing
    from src.t056.runtime import SingleAttemptJournal
    plan, ph, _ = load_plan()
    wanted = {(c['sample_id'], a) for c in public_cases(plan) for a in plan['arms']}
    present = {(r['sample_id'], a) for a in plan['arms'] for r in rows(OUT/'arms'/a/'results.jsonl')}
    if wanted != present: raise Abort('Do not grade an incomplete experiment')
    original = standing.Journal
    standing.Journal = SingleAttemptJournal
    try:
        for split in ('interface', 'formal'):
            standing.grade_available(split, out=OUT, art=ART)
    finally: standing.Journal = original
    save(OUT/'workflow_complete.json', dict(plan_sha256=ph, logical_results=len(present),
         logical_labels=len(rows(OUT/'judgments.jsonl')), unix=time.time()))


def reader_gate():
    plan, ph, _ = load_plan()
    r = [r for a in plan['arms'] for r in rows(OUT/'arms'/a/'results.jsonl') if r['split'] == 'interface']
    valid = sum(x['execution_status'] == 'success' for x in r)
    passed = len(r) == 6 and valid >= 5
    save(OUT/'reader_smoke_gate.json', dict(plan_sha256=ph, passed=passed, valid_terminal=valid,
         minimum=5, logical_count=len(r), correctness_used=False, unix=time.time()))
    if not passed: raise Abort('Reader technical gate failed; formal reading unrun')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['extract', 'read', 'grade', 'reader-gate'])
    p.add_argument('--split', choices=['interface', 'formal'], default='interface')
    p.add_argument('--arms', nargs='+', default=['A', 'B', 'L'])
    p.add_argument('--execute', action='store_true'); a = p.parse_args()
    if not a.execute: p.error('Workflow requires explicit --execute')
    with (OUT / ('.'+a.mode+'.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if a.mode == 'extract': extract(a.split)
        elif a.mode == 'read': asyncio.run(read(a.split, a.arms))
        elif a.mode == 'grade': grade()
        else: reader_gate()
