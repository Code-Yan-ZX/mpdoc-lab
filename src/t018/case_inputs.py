"""Reconstruct source-contract inputs, bind DocMemo traces, and record PDF checks."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import pymupdf

from src.t018.study import ROOT,OUT,read,write,sha


def main():
    cases=read(OUT/'history/case_sources.json')['cases']
    template=(ROOT/'prompts/doc_qa_prompt.txt').read_text()
    reconstructed=[]
    for c in cases:
        for name in ('legacy','official'):
            r=c['systems'][name];pages=r['reconstructed_qa_labels']
            path=Path(c['pdf_path'].replace('.pdf','.txt').replace('/documents/','/text_doc/'))
            fallback=False
            try:
                data=read(path)
                texts=[str(data[int(p)-1]) for p in pages]
            except (FileNotFoundError,IndexError,ValueError,KeyError):
                texts=['' for p in pages];fallback=True
            page_text='\n\n'.join(f'--- Page {p} Text ---\n{text}' for p,text in zip(pages,texts) if text.strip())
            prompt=template.format(QUESTION=c['input']['question'],DOCUMENT_SUMMARY=r['document_summary'].strip(),
                RETRIEVED_PAGE_NUMBERS=', '.join(map(str,pages)),PAGE_TEXT=page_text)
            with pymupdf.open(c['pdf_path']) as pdf:
                actual_page_text={str(p):pdf[p-1].get_text() for p in r['reconstructed_images']}
            reconstructed.append(dict(sample_id=c['sample_id'],system=name,source_contract_reconstruction=True,
                original_http_payload_recovered=False,prompt_text=prompt,
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                requested_page_labels=pages,image_physical_pages=r['reconstructed_images'],
                text_cache_path=str(path),text_cache_sha256=sha(path) if path.exists() else None,
                all_text_fallback=fallback,actual_pdf_page_text=actual_page_text,
                source_pdf_sha256=c['pdf_sha256']))
    write(OUT/'history/case_reconstructed_inputs.jsonl',reconstructed)
    # Sequential round0 starts are the original 1091 row identities. Never bind
    # DocMemo's misleading doc-only sample_id as a unique question identity.
    tracepath=ROOT/'research/results/T002/full_R1_trace.jsonl'
    segments=[];current=None
    for row in read(tracepath):
        if row.get('round')==0 and 'candidates' in row:
            current=dict(original_index=len(segments),events=[])
            segments.append(current)
        if current is not None:current['events'].append(row)
    original=read(OUT/'inputs/docmemo.jsonl');assert len(segments)==len(original)==1091
    output=[]
    for s,r in zip(segments,original):
        assert s['events'][0]['doc_id']==r['input']['doc_id']
        finals=[e for e in s['events'] if 'final_answer' in e]
        terminal_update=bool(finals and finals[-1].get('response_type')=='query_update' and r['final_answer'] is None)
        if finals and not terminal_update:assert finals[-1]['final_answer']==r['final_answer']
        output.append(dict(sample_id=r['sample_id'],input=r['input'],qa_final_matches=bool(finals and not terminal_update),
            terminal_query_update_without_final_answer=terminal_update,
            candidates=[e['candidates'] for e in s['events'] if 'candidates' in e],
            pages_for_qa=[e['pages_for_qa'] for e in s['events'] if 'pages_for_qa' in e],
            events=s['events']))
    write(OUT/'history/docmemo_trace_binding.jsonl',output)
    notes={
        '0002':'p14 chart gives some college or more 65→85 (+20); p10/current-finance is a different metric. All systems had p14. Do not attribute this loss to a missing annotated page.',
        '0179':'p3 Figure3 gives Sociology 287 total; official p18 Table8 header gives Sociology252 for validation/test context. Both values exist; dataset split/scope matters. Not a proof that no alternative total chain existed in official input.',
        '0120':'p5 chart labels US age30–49=72 and Germany=35, difference37; both legacy/official have p5. DocMemo saved73−35=38. Legacy finish_reason unknown, so verbose incomplete text is not proof of truncation.',
        '0911':'Original PDF has30 physical pages; lastp30 visually checked. Physical40–50 are out of range. Official saved labels include40–50 but renderer can only supply1,25,29 and text-indexing falls back empty. Legacy read30; DocMemo ended in unconsumed query_update, not a new negative evidence finding.',
        '0784':'p28 (printed26) has purple/pink turnstiles beside map where line3 is pink; p26 separately captions line3 carriage interior. Caption is not itself proof of turnstile identity. All three systems suppliedp28, so no page-absence explanation; DocMemo calls a visible no-entry sign a2.',
        '0673':'Question printedpage19 corresponds to physical22 camera network diagram, with3 cameras outsideChina; physical19 has IoT prose. Neither legacy nor official suppliedphysical22. Official score1 on3.0 does not certify visual access: p7 prose also mentions roadside cameras, and other alternative evidence is unproven.',
        '0236':'p9 visibly has a crowded transport-aircraft photo and pagefooter9. Both legacy/official include9, DocMemo does not; their label/image orders differ. Other-page maximum not exhaustively adjudicated. Missingannotation alone cannot establish absence of equivalent factual evidence.',
        '0201':'p30 diagram places MagSafe on left; right port hatch labels Headphone,USB2.0,Micro-DVI. Both systems and DocMemo had30; DocMemo includesMagSafe. This is side/object interpretation, not missing page.',
        '0724':'p50 shows wall/stair examples,51 prefabricated staircase,52 gang formwork. Legacy and official include allthree. Extra tunnel mentions and list phrasing vary; scores do not establish a selection-only cause.',
        '0961':'p21 explicitly says cold accelerates reaction involvingCFCs. Legacy only supplied3; official corrupt parser expanded to all21 and therefore includes21. Parser defects can add helpful evidence; anomaly is not automatically harm.',
        '0706':'p6 Figure3 has a red rectangle around a FragileX genetic diagram, not an identified stamp. Official/DocMemo include6; legacy includes1,6. Supports local object-type ambiguity, not imageabsence.',
        '0685':'p10/printed8 female-president chart splits allvoters,men,women,Trump,Clinton; noWhite/Black split there. p22 race-relations chart measures a different outcome. Both missing-condition and pagefooter issues exist; not an exhaustive full-PDF absence proof. Legacy list-type query_update was judged1; a score does not certify a clean final response.',
        '0606':'p42 contains EarthLink/AirTight logos, no phone numbers. Other contact pages41/43/44 were supplied differently; local42 check cannot prove full-document absence of two other phone contacts. Do not label this simple missingpage.',
        '0392':'Physicalp10 is a contact-name list, printed7, without a diagram on that page. Printed/physical interpretation is a separate ambiguity; only a few pages checked. Both systems suppliedphysical10; official still requested it in a list-type update.',
        '0117':'p7 gives overall military threat46→52;20 gives2021 total52;22 compares parties. Those are not an age65+ two-year comparison. Several relevant pages were already supplied; full-document absence unproven.',
        '0626':'p5 Table1 mapsProver9 toFOLIO, p6 explicitly evaluation204; p14 is an alternative statistics table in both actual input sets. Legacy savedtext includes204 yet judge0 while DocMemo1; binary judge provides no reason. Do not manufacture a retrieval/mapping cause or manually override label.',
        '0701':'p1 judge byline E.ScottBradley is not an end signature; p15 ends IT IS SO ORDERED/END OF DOCUMENT without signature. All have endpoints; official parser expands to15images but answers byline. Distinguish type/location of evidence.',
        '0920':'p17 staff portraits name Ghada,Ibrahim,Pranav,Haya; noAmy on inspectedpeoplepage. Allsystems include17; official savedthoughts also question whetherAmy exists. Full-document absence and exact extractor/finish source remain unknown.',
        '0773':'p2 Figure1 has green text-token squares and blue image-token squares, caption confirms colors; no redsquare in thisfigure. Both systems include1,2; answer-format/extraction differences remain possible, not confirmed.',
        '0804':'p10 dashboard has small KPI/donut elements;17 is a platform block diagram. Inspectedpages5/8/10/17 do not prove no line plot anywhere. Official parser expanded toall20pages; broad coverage and verbose answer do not alone establish harm or truncation.',
    }
    checked=[]
    for c in cases:
        sid=c['sample_id'];extra=[]
        for p in sorted(Path('/home/yzx/doct/artifacts/T018/case_images').glob(sid+'_extra_p*.png')):
            extra.append(dict(path=str(p),sha256=sha(p),page=int(re.search(r'_p(\d+)\.png',p.name).group(1))))
        checked.append(dict(sample_id=sid,source_case_file='history/case_sources.json',
            pdf_sha256=c['pdf_sha256'],inspected_images=c['images']+extra,
            findings=notes[sid[5:]],not_an_accuracy_judgment=True,
            alternative_evidence_considered=True,exhaustive_absence_claim=False))
    write(OUT/'history/case_checks.json',dict(cases=checked,n=20,selection_predefined=True,
        not_population_cause_rates=True,docmemo_trace_sha256=sha(tracepath),
        docmemo_trace_bound_rows=len(output),docmemo_qa_final_matches=sum(r['qa_final_matches'] for r in output)))
    print('reconstructed inputs',len(reconstructed),'cases checked',len(checked),'DocMemo trace rows',len(output))


if __name__=='__main__':main()
