"""CPU-only T043 preparation; selection never uses predictions or scores.

Conditional cohort uses all34 pre-existing source certifications in their
original T039 order, plus the original2 interface PDFs. Natural confirmation
is separately prepared only when called; it restores frozen T029 QA messages.
Questions/labels/images live only under the external artifact directory.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T043')
T039 = Path('/home/yzx/doct/artifacts/T039/headroom')
R039 = ROOT / 'research/results/T039/headroom'


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def read(path):
    return json.loads(Path(path).read_text())


def need(condition, message):
    if not condition:
        raise ValueError(message)


def save(path, value, *, jsonl=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    body = b''.join(canonical(r) + b'\n' for r in value) if jsonl else canonical(value) + b'\n'
    if path.exists():
        need(path.read_bytes() == body, f'Immutable artifact differs: {path}')
    else:
        path.write_bytes(body)
    return hashlib.sha256(body).hexdigest()


def public_case(case):
    keys = ('sample_id', 'split', 'pdf_sha256', 'images', 'images_by_arm', 'method_context', 'seed')
    result = {k: deepcopy(case[k]) for k in keys if k in case}
    result['input'] = {k: case['input'][k] for k in ('doc_id', 'question')}
    return result


def _bound(path, expected, bindings):
    path = Path(path)
    actual = sha(path)
    need(actual == expected, f'Existing source SHA differs: {path}')
    bindings[str(path)] = actual
    return path


def _render_image(record, pdf_sha256, bindings):
    render = record['render']; path = _bound(render['path'], render['sha256'], bindings)
    need(render['dpi'] == 150 and render['colorspace'] == 'RGB' and
         render['alpha'] is False and render['complete_original_page'] is True,
         'Require original complete150dpi RGB page')
    import struct
    body = path.read_bytes()
    need(body.startswith(b'\x89PNG\r\n\x1a\n') and
         struct.unpack('>II', body[16:24]) == (render['width'], render['height']),
         'Original PNG dimensions differ')
    return dict(page=record['page_1based'], path=str(path), sha256=render['sha256'],
                width=render['width'], height=render['height'], dpi=150,
                pdf_sha256=pdf_sha256, whole_page=True)


def prepare_conditional(output=ART):
    output = Path(output); bindings = {}
    selection_path = R039 / 'selection_receipt.json'; selection = read(selection_path)
    for path, expected in selection['artifacts'].items():
        _bound(path, expected, bindings)
    mapping_receipt_path = R039 / 'oracle_mapping_receipt.json'
    encoder_plan_path = R039 / 'encoder_plan.json'; encoder_plan = read(encoder_plan_path)
    _bound(mapping_receipt_path, encoder_plan['source_mapping_receipt']['sha256'], bindings)
    mapping_receipt = read(mapping_receipt_path)
    mapping_path = _bound(mapping_receipt['mapping_path'], mapping_receipt['mapping_sha256'], bindings)
    mappings = rows(mapping_path); mapping = {r['sample_id']: r for r in mappings}
    formal = rows(T039 / 'cohort.jsonl'); interface = rows(T039 / 'interface_cohort.jsonl')
    need([r['sample_id'] for r in formal] == selection['selected_sample_ids'], 'T039 fixed order changed')
    need([r['sample_id'] for r in interface] == selection['interface_sample_ids'], 'T039 interface order changed')
    certified = [r for r in formal if mapping[r['sample_id']]['status'] == 'SOURCE_CERTIFIED']
    unknown = [r for r in formal if mapping[r['sample_id']]['status'] != 'SOURCE_CERTIFIED']
    need(len(certified) == 34 and len(unknown) == 14 and len(interface) == 2, 'Expected34+14/2 source split')
    opportunities_path = R039 / 'opportunity.json'; opportunities = read(opportunities_path)
    opportunities = {r['sample_id']: r for r in opportunities['cases']}
    index_path = R039 / 'retrieval_index.json'; index = read(index_path)
    rankings = {r['sample_id']: r for r in index['cases']}
    # Labels are accessed after the entire identity selection is fixed above.
    label_path = T039 / 'native_label_adapters.jsonl'
    labels = {r['sample_id']: r for r in rows(label_path)}
    cases = []
    for split, selected in [('interface', interface), ('formal', certified)]:
        for position, original in enumerate(selected):
            sid = original['sample_id']; ref = rankings[sid]
            ranking_path = _bound(ref['path'], ref['sha256'], bindings)
            ranking = read(ranking_path)
            need(ref['pdf_sha256'] == original['pdf_sha256'] and
                 ref['question_sha256'] == original['question_sha256'], 'Ranking identity differs')
            if split == 'formal':
                source = mapping[sid]; detail = opportunities[sid]
                need(source['support_pages'] == detail['support_pages'] and
                     detail['status'] == 'SOURCE_CERTIFIED', 'Source mapping differs')
                selected_pages = detail['O_pages']
                oracle_pages = source['support_pages']
                cert = _bound(source['source_certificate_path'], source['certification_receipt_sha256'], bindings)
                need(read(cert)['support_pages'] == oracle_pages, 'Certificate support differs')
            else:
                source = None; selected_pages = ranking['selected_reader_pages']; oracle_pages = selected_pages
            need(len(selected_pages) == 8 and selected_pages == sorted(selected_pages), 'Expected fixed sorted8 pages')
            records = {r['page_1based']: r for r in ranking['source_measurements']}
            images = [_render_image(records[p], original['pdf_sha256'], bindings) for p in selected_pages]
            oracle_images = [im for im in images if im['page'] in oracle_pages]
            need(len(oracle_images) == len(oracle_pages), 'Certified support not entirely present')
            label = labels[sid]
            need(label['judge_ground_truth_row']['question'] == original['question'] and
                 label['judge_ground_truth_row']['doc_id'] == original['doc_id'], 'Native label identity differs')
            case = dict(sample_id=sid, split=split, input=deepcopy(label['judge_ground_truth_row']),
                pdf_sha256=original['pdf_sha256'], pdf_path=original['pdf_path'],
                images=images, images_by_arm={'O':oracle_images},
                method_context={'kind':'t039_conditional'}, seed=43001+len(cases),
                source=dict(study='T039_HEADROOM', source_cohort_position=selection['selected_sample_ids'].index(sid) if split=='formal' else position,
                    certification_status='SOURCE_CERTIFIED' if split=='formal' else 'INTERFACE_UNCERTIFIED',
                    source_page_policy='certified_support_then_original_RRF_fill_to8' if split=='formal' else 'original_RRF_top8',
                    support_pages=oracle_pages if split=='formal' else None,
                    question_sha256=original['question_sha256'], native_answer=deepcopy(label['native_answer']),
                    native_answer_sha256=label['native_answer_sha256'], label_adapter_sha256=hashlib.sha256(canonical(label)).hexdigest(),
                    certification_path=source['source_certificate_path'] if source else None))
            cases.append(case)
    for path in (selection_path, mapping_receipt_path, encoder_plan_path, opportunities_path, index_path, label_path, Path(__file__)):
        bindings[str(path)] = sha(path)
    files = {'cases.jsonl':save(output/'cases.jsonl', cases, jsonl=True),
             'public_cases.jsonl':save(output/'public_cases.jsonl', [public_case(c) for c in cases], jsonl=True)}
    receipt = dict(schema='T043_conditional_data_v1', cases=len(cases), formal=34, interface=2,
        physical_pdfs=len({c['pdf_sha256'] for c in cases}), formal_original_images=272,
        formal_oracle_images=sum(len(c['images_by_arm']['O']) for c in cases if c['split']=='formal'),
        support_page_count_distribution=dict(Counter(len(c['images_by_arm']['O']) for c in cases if c['split']=='formal')),
        selected_formal_ids=[c['sample_id'] for c in cases if c['split']=='formal'],
        unknown_excluded_from_conditional_ids=[r['sample_id'] for r in unknown],
        selection_uses_predictions=False, selection_uses_scores=False,
        conditional_on_source_certification=True, type_scope='extract/Understanding;31single+3double-support',
        independent_confirmation=False, oracle_arm_can_trigger_expansion=False,
        labels_absent_from_public_cases=True, images_checked_sha256=True,
        generation_calls=0, judge_calls=0, bindings=bindings, output_sha256=files)
    save(output/'selection_receipt.json', receipt)
    return receipt


def select_natural_candidates(public, pdfs, *, limit=48, exclude_sample_ids=(), exclude_pdf_sha256=()):
    """All1091 identities sorted by specified salt; no output/score inspection."""
    need(len(public) == 1091 and len({r['sample_id'] for r in public}) == 1091, 'Need all1091 fixed identities')
    excluded_ids, excluded_pdfs = set(exclude_sample_ids), set(exclude_pdf_sha256)
    ordered = sorted(public, key=lambda r:(hashlib.sha256(('T043-natural:'+r['sample_id']).encode()).hexdigest(),r['sample_id']))
    selected, seen, decisions = [], set(), []
    for row in ordered:
        pdf = pdfs[row['input']['doc_id']]; pdfsha = pdf['sha256']
        reason = ('explicit_exclusion' if row['sample_id'] in excluded_ids or pdfsha in excluded_pdfs else
                  'duplicate_physical_pdf' if pdfsha in seen else 'after_fixed_limit' if len(selected)>=limit else 'selected')
        decisions.append(dict(sample_id=row['sample_id'], pdf_sha256=pdfsha, decision=reason))
        if reason == 'selected':
            selected.append(dict(row,pdf_path=pdf['real_path'],pdf_sha256=pdfsha,total_pages=pdf['pages']))
            seen.add(pdfsha)
    need(len(selected)==limit, 'Insufficient distinct PDFs; do not replace using outcomes')
    return selected, decisions


def prepare_natural(output=ART/'natural', *, exclude_sample_ids=(), exclude_pdf_sha256=(), limit=48):
    """Prepare only; caller gates this separately from the conditional pilot.

    Availability/resource failures after selection block preparation without
    replacement. Exact original QA settings are retained under source_config;
    runtime must use original per-case seed for exact A replay.
    """
    from src.t042 import data as old
    output = Path(output)
    audit = read(old.PDF_AUDIT); pdfs={r['file']:r for r in audit['files']}
    public = [{k:r[k] for k in ('sample_id','dataset_index','input','pages_for_qa','trace_path','trace_sha256','seed','stage_calls')} for r in rows(old.RESULTS)]
    selected, decisions = select_natural_candidates(public,pdfs,limit=limit,
        exclude_sample_ids=exclude_sample_ids,exclude_pdf_sha256=exclude_pdf_sha256)
    save(output/'selection.jsonl', selected, jsonl=True); save(output/'selection_decisions.jsonl',decisions,jsonl=True)
    selected_ids={r['sample_id'] for r in selected}; requests={}
    for request in rows(old.REQUESTS):
        if request['sample_id'] in selected_ids and request['stage']=='qa' and request['event']=='end':
            need(request['sample_id'] not in requests, 'Multiple original QA requests')
            requests[request['sample_id']]=request
    labels={r['sample_id']:r['analysis_input'] for r in rows(old.COHORT) if r['sample_id'] in selected_ids}
    cases=[]; bindings={}
    bad_docs=set(audit['hash_mismatch_files'])|set(audit['size_mismatch_files'])
    for row in selected:
        sid=row['sample_id']
        need(row['input']['doc_id'] not in bad_docs, 'Selected known PDF identity anomaly; no replacement')
        need(sid in requests and row['stage_calls']['qa']==1, 'Selected case lacks exactly one original QA payload; no replacement')
        _bound(row['pdf_path'],row['pdf_sha256'],bindings)
        trace=read(_bound(row['trace_path'],row['trace_sha256'],bindings)); req=requests[sid]; wire=req['request_wire']
        wire_path=_bound(wire['path'],wire['stored_sha256'],bindings); body=gzip.decompress(wire_path.read_bytes())
        need(hashlib.sha256(body).hexdigest()==wire['sha256']==req['request_sha256'],'Original QA payload SHA differs')
        payload=json.loads(body); need(payload['seed']==row['seed'] and payload['max_tokens']==16384,'Original sampling differs')
        messages=deepcopy(payload['messages']); refs=[p for m in messages for p in m['content'] if p['type']=='image_url']
        pages=row['pages_for_qa']; need(pages==trace['pages_for_qa'] and len(refs)==len(pages),'Original pages differ')
        images=[]
        for n,part in enumerate(refs):
            url=part['image_url']['url']; need(url.startswith('data:image/png;base64,'),'Original image encoding differs')
            png=base64.b64decode(url.split(',',1)[1],validate=True); pngsha=hashlib.sha256(png).hexdigest()
            prov=req['image_provenance'][n]; need(pngsha==prov['canonical_png_sha256']==req['images'][n]['sha256'],'Original PNG differs')
            path=output/'images'/row['pdf_sha256']/f'p{pages[n]:04d}-{pngsha}.png'; save_bytes(path,png)
            images.append(dict(page=pages[n],path=str(path),sha256=pngsha,width=prov['width'],height=prov['height'],dpi=150,
                               decoded_rgb_sha256=prov['decoded_rgb_sha256'],whole_page=True))
            part.clear();part.update(type='image_ref',page=pages[n])
        payload_path=output/'source_qa_payloads'/(sid+'.json');save_bytes(payload_path,body)
        label=labels[sid];need(label['question']==row['input']['question'],'Native QA label differs')
        cases.append(dict(sample_id=sid,split='formal',input={k:label[k] for k in ('doc_id','question','answer','evidence_pages')},
            pdf_sha256=row['pdf_sha256'],images=images,seed=row['seed'],method_context=dict(kind='exact_frozen_qa',messages=messages,
                source_payload_sha256=hashlib.sha256(body).hexdigest()),
            source_qa_payload_path=str(payload_path),source_qa_payload_sha256=hashlib.sha256(body).hexdigest(),
            source_config={k:deepcopy(v) for k,v in payload.items() if k!='messages'},
            source=dict(source_payload_path=str(payload_path),source_payload_sha256=hashlib.sha256(body).hexdigest(),
                trace_path=row['trace_path'],trace_sha256=row['trace_sha256'],pdf_path=row['pdf_path'])))
    save(output/'cases.jsonl',cases,jsonl=True);save(output/'public_cases.jsonl',[public_case(c) for c in cases],jsonl=True)
    receipt=dict(schema='T043_natural_data_v1',cases=len(cases),selection_salt='T043-natural:',
        excluded_sample_ids=sorted(exclude_sample_ids),excluded_pdf_sha256=sorted(exclude_pdf_sha256),
        selected_ids=[r['sample_id'] for r in selected],labels_used_in_selection=False,
        predictions_used_in_selection=False,scores_used_in_selection=False,source_payloads_restored=True,
        original_seed_required=True,unavailable_selected_cases='block_no_replacement',
        independent_confirmation=False,generation_calls=0,judge_calls=0,bindings=bindings,
        cases_sha256=sha(output/'cases.jsonl'),public_cases_sha256=sha(output/'public_cases.jsonl'))
    save(output/'selection_receipt.json',receipt)
    return receipt


def save_bytes(path, body):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():need(path.read_bytes()==body,'Immutable bytes differ')
    else:path.write_bytes(body)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--output',type=Path,default=ART)
    args=parser.parse_args();r=prepare_conditional(args.output)
    print(json.dumps({k:r[k] for k in ('schema','cases','formal','interface','formal_original_images','formal_oracle_images','generation_calls','judge_calls')},ensure_ascii=False))


if __name__=='__main__':main()
