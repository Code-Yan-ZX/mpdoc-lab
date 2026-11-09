"""Focused, read-only CPU receipts for ten additional historical L failures."""
import base64, gzip, hashlib, io, json, re
from pathlib import Path
import pymupdf
from PIL import Image

ROOT=Path(__file__).resolve().parents[4]
OUT=Path(__file__).resolve().parent
IDS=['mmlb-'+s for s in ['0726','0752','0791','0840','0854','0880','0953','0966','1023','1086']]
PAGES={'0726':[17,18],'0752':[15,32],'0791':[36,37,38],'0840':[6],
       '0854':[1,55,58,64],'0880':[48,49,50,51],'0953':[5,8],
       '0966':[39],'1023':[38,51,52,53],'1086':[39,40]}
VISITED={'0726':[17,18],'0752':[15,32],'0791':[36,37,38],'0840':[6],
         '0854':[64],'0880':[49,50],'0953':[8],'0966':[39],
         '1023':[],'1086':[]}

def lines(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def jread(p):return json.loads((gzip.open(p,'rt').read() if str(p).endswith('.gz') else Path(p).read_text()))
def resize_sha(p):
    im=Image.open(p);b=io.BytesIO()
    im.resize((int(im.width*.5),int(im.height*.5)),Image.Resampling.LANCZOS).save(b,format='JPEG',quality=85,optimize=True)
    return hashlib.sha256(b.getvalue()).hexdigest()

joint={r['sample_id']:r for r in lines(ROOT/'research/results/T058/complementarity/joint160.jsonl')}
labels={r['sample_id']:r for r in lines(ROOT/'research/results/T049/judgments.jsonl') if r['arm']=='B_doclens'}
events=[]
for task in ['T045','T048']:
    for r in lines(ROOT/f'research/results/{task}/generation_requests.jsonl'):
        if r.get('sample_id') in IDS and r.get('arm')=='B_doclens' and r.get('event')=='end':
            r['_journal']=f'research/results/{task}/generation_requests.jsonl';events.append(r)
v2path=Path('/home/yzx/doct/artifacts/datasets/MMLongBench-Doc-V2/data/corrections/corrections.json')
corrections=jread(v2path)
output=[]
for sid in IDS:
    short=sid[-4:];r=joint[sid];m=r['methods']['B_doclens'];p=m.get('trace_path')
    if p is None:p=f'/home/yzx/doct/artifacts/T045/traces/B_doclens/{sid}.json'
    tr=jread(p);o=tr['official_result'];pdf=Path('/home/yzx/doct/artifacts/datasets/MMLongBench-Doc/documents')/r['doc_id']
    d=pymupdf.open(pdf)
    natives={str(n):d[n-1].get_text() for n in PAGES[short]}
    receipt=[]
    for e in events:
        if e['sample_id']!=sid:continue
        if e.get('status_code')!=200:
            receipt.append(dict(request_id=e['request_id'],stage=e['stage'],outcome=e.get('outcome'),
                                status_code=e.get('status_code'),comment='Historical unresolved original retained; successful technical replacement audited separately'))
            continue
        assert sha(e['request']['path'])==e['request']['sha256']
        assert sha(e['response']['path'])==e['response']['sha256']
        q=jread(e['request']['path']);resp=jread(e['response']['path'])
        parts=[x for msg in q['messages'] if isinstance(msg['content'],list) for x in msg['content']]
        pages=[int(re.match(r'---- Screenshot of page (\d+) ----',x['text'])[1]) for x in parts
               if x['type']=='text' and re.match(r'---- Screenshot of page (\d+) ----',x['text'])]
        rr=dict(request_id=e['request_id'],stage=e['stage'],request=e['request'],response=e['response'],
                actual_pages=pages,image_count=sum(x['type']=='image_url' for x in parts),
                candidates=len(resp['choices']),finish_reasons=[c['finish_reason'] for c in resp['choices']],
                journal=e['_journal'],received_status=200,wire_hashes_checked=True)
        if 'AnswerSampler' in e['stage']:
            assert pages==tr['pages_for_qa']
            assert all(c['message']['content']==o[f'cand{i}_response'] for i,c in enumerate(resp['choices'],1))
            rr['raw_candidates_equal_trace']=True
            source_by_page={p['page']:p for p in tr['resources']['page_resources']}
            keyed=[];cur=None;screenshot=False
            for idx,x in enumerate(parts):
                if x['type']=='text':
                    match=re.match(r'---- Screenshot of page (\d+) ----',x['text'])
                    if match:cur=int(match[1]);screenshot=True
                    continue
                if cur in PAGES[short]:
                    candidates=([source_by_page[cur]['image_path']] if screenshot else source_by_page[cur]['crop_paths'])
                    b=base64.b64decode(x['image_url']['url'].split(',',1)[1]);h=hashlib.sha256(b).hexdigest()
                    matches=[p for p in candidates if resize_sha(p)==h]
                    assert len(matches)==1,(sid,idx,cur,matches)
                    keyed.append(dict(page=cur,content_index=idx,kind='screenshot' if screenshot else 'element_crop',
                                      wire_image_sha256=h,source_path=matches[0],source_sha256=sha(matches[0]),
                                      exact_author_resize_match=True))
                screenshot=False
            rr['focused_images']=keyed
            rr['review_pages_absent_from_sampler']=[n for n in PAGES[short] if n not in pages]
        if 'Adjudicator' in e['stage']:
            assert rr['image_count']==0
            assert resp['choices'][0]['message']['content']==o['adjudicator_response']
            rr['raw_adjudicator_equal_trace']=True
        receipt.append(rr)
    source_assets=[]
    for n in PAGES[short]:
        pg=next(p for p in tr['resources']['page_resources'] if p['page']==n)
        source_assets.append(dict(page=n,image_path=pg['image_path'],image_sha256=sha(pg['image_path']),
                                  markdown_path=pg['markdown_path'],markdown_sha256=sha(pg['markdown_path']),
                                  markdown=Path(pg['markdown_path']).read_text()))
    output.append(dict(sample_id=sid,question=o['question'],preprocessed_question=o.get('preprocessed_question'),
                       doc_id=r['doc_id'],pdf_path=str(pdf),pdf_sha256_inherited=labels[sid]['pdf_sha256'],
                       pdf_hash_recomputed=False,trace_path=p,trace_sha256=sha(p),
                       standing_score=labels[sid]['score'],standing_reference=labels[sid]['raw_judgment']['ground_truth'],
                       reference_pages=labels[sid]['raw_judgment']['evidence_pages'],
                       navigator_union=tr['candidate_pages'],sampler_pages=tr['pages_for_qa'],
                       navigator_candidates=[dict(candidate=i,pages=o.get(f'pgnav_cand{i}_located_pages'),
                           prediction=o.get(f'pgnav_cand{i}_prediction','')[:800]) for i in range(1,9)],
                       candidates=[dict(candidate=i,prediction=o[f'cand{i}_prediction'],analysis=o[f'cand{i}_analysis']) for i in range(1,9)],
                       final_prediction=tr['final_answer'],adjudicator_analysis=o['adjudicator_analysis'],
                       wire_receipts=receipt,source_native_text=natives,source_assets=source_assets,
                       source_images_visually_inspected=VISITED[short],
                       exact_v2_correction_matches=[c for c in corrections if c.get('doc_id')==r['doc_id'] and c.get('question')==o['question']]))

OBS={
'0726':dict(category='answer_granularity_and_scope',source_facts=['p17 title is CIRCULAR AND OCTAGONAL COLUMNS with steel/timber diagram labels.',
    'p18 title is COLUMN BRACING FORMWORK with several bracing diagrams; both pages were in actual sampler input.'],
    observed_chain='Sampler candidate7 explicitly identifies p18 bracing but excludes it as supporting elements. Adjudicator adopts diagram-label/material granularity on p17 and excludes bracing.',
    unknown='The meaning of special forms and requested naming granularity is not defined. No intervention establishes which scope policy generalizes.'),
'0752':dict(category='target_term_and_system_boundary',source_facts=['p15 central block is ECU with six named INJECTOR outputs and COLD START INJECTOR.',
    'p32 is a different fuel-system drawing with four injectors and an ECU. The question instead names EFI.'],
    observed_chain='All eight sampler candidates answer7 by counting ECU outputs on p15; adjudicator explicitly interprets them as EFI outputs. Standing reference is NA.',
    unknown='ECU outputs versus whole EFI system outputs is a real target-boundary change, but the source alone does not prove whether the intended query accepts that substitution. E/F NA answers cite empty inputs, not demonstrated term discrimination.'),
'0791':dict(category='map_location_legend_binding',source_facts=['physical37/printed318 has eating marker23 between36th and37th Ave.',
    'physical36/printed317 key names23 Cassava under Eating; all required pages were actually supplied.'],
    observed_chain='All eight candidates choose other names/items. Adjudicator receives no images and uses their disagreement to conclude NA, without inspecting marker23 and its key.',
    unknown='Observed map-to-legend binding is wrong in the returned traces; whether resolution, targeted localization, or source-aware verification repairs it is untested.'),
'0840':dict(category='question_reference_output_scope',source_facts=['p6 chart shows Physical albums29->24, Digital albums24->21, Digital tracks27->21.',
    'Question says albums; reference includes Digital tracks.'],
    observed_chain='Candidate1 explicitly notices tracks also declined but excludes them because of the word albums. Other candidates and adjudicator use the same scope.',
    unknown='Cannot equate this narrow wording interpretation with failure to perceive tracks; intended output scope needs annotation clarification.'),
'0854':dict(category='known_wrong_document_identity',source_facts=['T022 source audit established this filename has identical local bytes to the digital marketing framework document.',
    'Actually supplied p64 visually says A Digital Measurement Framework Objective; source questions concern climate gases/countries.'],
    observed_chain='Actual sampler receives physical64-100 of marketing slides; all8 candidates and adjudicator returnNA.',
    unknown='This resource identity anomaly prevents clean method attribution. Third-party V2 also records corpus_defect, but is not official correction authority.'),
'0880':dict(category='dataset_count_unit_and_range_unresolved',source_facts=['Actual physical/printed49 shows tables19-21, including repeated MMLU; physical/printed50 shows tables22-24, including AGI Eval sub-benchmarks and SAT-en variants.',
    'Question says pages49-50; reference evidence says48,49 and reference13.'],
    observed_chain='Candidates differ over repeated datasets, suites versus sub-benchmarks, and SAT-en variants. Adjudicator counts distinct reported headers across49+50, yielding24.',
    unknown='The audit cannot certify the reference counting unit/range or establish13 from the stated scope. Do not force a definition using the answer key; needs independent annotation.'),
'0953':dict(category='chart_threshold_and_boundary_count',source_facts=['p8 chart has explicit4000 horizontal threshold with narrow bars near the two ends.',
    'Candidate8 counts11 bars, while candidate2/4/7 use1955-1963=9.'],
    observed_chain='Adjudicator selects9 through agreement and standard historical peak language. The source chart and candidate8 both supply a threshold-count alternative; no source image reaches adjudicator.',
    unknown='Single-reviewer source inspection supports an eleven-bar reading but does not regrade; targeted boundary checks versus image resolution remain untested.'),
'0966':dict(category='source_reference_language_scope_unresolved',source_facts=['p39 image visibly contains3 distinct glyphs 守/破/離 with Shu/Ha/Ri labels.'],
    observed_chain='All navigator and sampler candidates count3; adjudicator agrees, while standing reference isNA. E/F standing-NA outputs cite empty retrieved content.',
    unknown='No source supports calling this simply a visual miscount. Intended language classification/question validity requires annotation review; E/F have not shown better character discrimination.'),
'1023':dict(category='unstated_financial_metric_definition_and_missing_note',source_facts=['p38 native balance sheet: assets59268, currentLTdebt799, LTdebt6692; p53 lease liabilities3916.',
    'Sampler includes38/51/52 but excludes53. (799+6692)/59268=.126394; adding3916 gives.192464.'],
    observed_chain='Candidates debate interest-bearing debt versus liabilities. Adjudicator selects approximately.13 and mentions41 short-term borrowings, without receiving p53 leases. Third-party V2 adds an explicit lease-inclusion definition to the question.',
    unknown='Reference convention was not stated in the original question. The arithmetic match does not make that convention uniquely correct or prove routing should recover it.'),
'1086':dict(category='unstated_financial_metric_definition',source_facts=['p39 native balance sheet: totalassets15803,cash1874,equity2795,currentdebt16,LTdebt1160.',
    'Assets-cash=13929; debt+equity=3971; both operands are in the actual sampler pages.'],
    observed_chain='Candidates propose multiple formulas and include long looped explanations. Adjudicator imposes debt+equity and answers3971. Third-party V2 rewrites question to specify assets less cash.',
    unknown='Original question did not define invested capital. Do not classify this as simple OCR/arithmetic failure or fix the convention from the reference.'),
}
for c in output:c['source_observation']=OBS[c['sample_id'][-4:]]
out=dict(status='PASS',generation_calls=0,judge_calls=0,new_grades=False,standing_changed=False,
         selection='Ten assigned previously unreviewed historical 160-cohort DocLens standing failures; all retained',
         pdf_identity='Inherited fixed original T045/T048 identity; original native text read, no full PDF rehash',
         v2_corrections_source=dict(path=str(v2path),sha256=sha(v2path),provider='Third-party VectifyAI/MMLongBench-Doc-V2, not original dataset official errata',purpose='Diagnostic annotation evidence only; no regrading'),
         successful_wire_pairs_checked=sum(s.get('wire_hashes_checked',False) for c in output for s in c['wire_receipts']),
         focused_actual_images_exactly_matched=sum(len(s.get('focused_images',[])) for c in output for s in c['wire_receipts']),
         limits=['Posthoc exposed development data, no new accuracy or causal repair claim.',
                 'Source visual inspection is single-reviewer; unknowns are retained.',
                 'Receipt matching proves provided pixels, not internal attention/use.',
                 'Original unknown request on 1086 retained; cannot infer original outcome from technical replacement.'],
         cases=output)
(OUT/'batch_b.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k!='cases'},ensure_ascii=False))
