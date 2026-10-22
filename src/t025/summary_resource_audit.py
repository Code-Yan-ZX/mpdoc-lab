"""Trace exact placeholder/empty summary artifacts into existing requests.

This is a descriptive resource audit, not an ablation or correctness judgment.
An unrelated placeholder page is never counted as the cause of a case's score.
"""
from collections import Counter
import hashlib
import gzip
import json
import re
from pathlib import Path
from src.t025.compare import text_of,tag

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'research/results/T025'
ART=Path('/home/yzx/doct/artifacts')
METHODS=['sd','sdp']
PATTERNS=['[Main text content summary here]','<table_summary>...</table_summary>','[Summary of the main text content]']


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest_text(s): return hashlib.sha256(s.encode()).hexdigest()
def rows(path): return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def main():
    lineage_path=ROOT/'research/results/T022/provenance/resource_lineage.json'
    lineage=json.loads(lineage_path.read_text())
    roots={'sd':ART/'SimpleDoc/outputs/qwen35_9b/summaries','sdp':ART/'mmlb/qwen35_9b/summaries'}
    lineage_keys={'sd':'sd_summaries','sdp':'sdp_docmemo_page_summaries'}
    inventory={}; summaries={}; source_hashes={str(lineage_path):sha(lineage_path)}
    for method in METHODS:
        expected={r['doc_id']:r['sha256'] for r in lineage[lineage_keys[method]]['docs']}
        docs=[]; counts=Counter(); summaries[method]={}
        for path in sorted(roots[method].glob('*.pdf.json')):
            assert sha(path)==expected[path.name],path
            source_hashes[str(path)]=sha(path)
            data=json.loads(path.read_text()); pages=data['pages']; flagged=[]; empty=[]
            for page,spec in pages.items():
                text=spec.get('summary','') if isinstance(spec,dict) else str(spec)
                text=text or ''
                hit=[pattern for pattern in PATTERNS if pattern in text]
                if hit: flagged.append({'physical_page':int(page),'patterns':hit,'summary_sha256':digest_text(text),'verbatim':text})
                if not text.strip(): empty.append(int(page))
            doc_id=path.name[:-5]
            summaries[method][doc_id]={'pages':pages,'placeholder_pages':{r['physical_page'] for r in flagged},'empty_pages':set(empty)}
            counts['documents']+=1;counts['pages']+=len(pages);counts['exact_placeholder_pages']+=len(flagged);counts['empty_pages']+=len(empty);counts['documents_with_placeholder']+=bool(flagged)
            docs.append({'doc_id':doc_id,'path':str(path),'sha256':sha(path),'page_count':len(pages),'exact_placeholder_pages':flagged,'empty_pages':empty})
        inventory[method]={'counts':dict(counts),'documents':docs}
    cases=rows(OUT/'cohort.jsonl'); mechanical={r['sample_id']:r for r in rows(OUT/'mechanical_comparison.jsonl')}
    per_case=[]; groups={m:Counter() for m in METHODS}
    for case in cases:
        sides={}; comparison=mechanical[case['sample_id']]
        for method in METHODS:
            src=summaries[method][case['input']['doc_id']]
            retrieval=comparison['methods'][method]['first_retrieval'];shown=set(retrieval['presented_pages']);block=retrieval['summary_blocks']
            flagged=sorted(src['placeholder_pages']&shown)
            wire_source=retrieval['request_source']
            wire_body=gzip.decompress(Path(wire_source['path']).read_bytes())
            assert hashlib.sha256(wire_body).hexdigest()==wire_source['body_sha256']
            region=tag(text_of(json.loads(wire_body)),'page_summaries')
            heads=list(re.finditer(r'^Page ([0-9]+): ',region,re.M))
            actual_blocks={int(h[1]):region[h.end():heads[i+1].start() if i+1<len(heads) else len(region)] for i,h in enumerate(heads)}
            wire_markers={str(page):[marker for marker in PATTERNS if marker in actual_blocks.get(page,'')] for page in flagged}
            assert all(wire_markers.values()),(case['sample_id'],method,'static markers absent from actual request')
            exact=[]
            for page in flagged:
                text=src['pages'][str(page)]['summary']
                if str(page) in block and digest_text(text)==block[str(page)]['sha256']:exact.append(page)
            qa={p for ev in case['results_by_method'][method].get('qa_inputs',[]) for p in ev['image_physical_pages']}
            annotated=set(case['input'].get('evidence_pages',[]))
            sides[method]={'actual_first_navigation_placeholder_pages':flagged,'placeholder_blocks_exact_static_to_wire':exact,
                'actual_wire_literal_markers_by_page':wire_markers,
                'static_block_hash_mismatch_note':'Last-block trailing separator/whitespace can differ; literal markers above are independently verified in actual per-page wire blocks.',
                'placeholder_on_annotated_pages_locator_only':sorted(src['placeholder_pages']&annotated),
                'qa_images_whose_original_summary_is_placeholder':sorted(src['placeholder_pages']&qa),
                'empty_candidate_summary_pages':sorted(src['empty_pages']&set(comparison['methods'][method]['first_candidate_rank'])),
                'source_request':retrieval['request_source']}
            if flagged: groups[method][case['direction']]+=1
        per_case.append({'sample_id':case['sample_id'],'direction':case['direction'],'doc_id':case['input']['doc_id'],'methods':sides})
    producer_paths=[ART/'SimpleDoc/preprocess/generate_summaries.py',ART/'DocMemo/preprocess/generate_summaries.py',
                   ART/'SimpleDoc/prompts/general_summary_prompt.txt',ART/'DocMemo/prompts/general_summary_prompt.txt',
                   ART/'run_sd_summaries.sh',ART/'gen_summaries.sh']
    for path in producer_paths:source_hashes[str(path)]=sha(path)
    official=(producer_paths[0]).read_text(); local=(producer_paths[1]).read_text()
    assert "response.find('<summary>')" in official and "response.find('</summary>')" in official
    assert '"enable_thinking": False' in local and 'get_text()' in local
    data={'version':'T025_existing_summary_resource_audit_v1','new_generation_requests':0,'new_judge_requests':0,
          'exact_patterns':PATTERNS,'global_existing_resource_inventory':inventory,'fixed224_navigation_exposure_counts':{m:dict(v) for m,v in groups.items()},
          'cases':per_case,'producer_source_observations':{
              'official_first_summary_tag_extraction':{'path':str(producer_paths[0]),'sha256':sha(producer_paths[0]),'verbatim_code':["start_idx = response.find('<summary>')","end_idx = response.find('</summary>')"],'stored_per_page_fields':'page_num, summary (or error); original full response is not written by this code'},
              'local_docmemo_source':{'path':str(producer_paths[1]),'sha256':sha(producer_paths[1]),'explicit_thinking_false':True,'adds_nonempty_original_pdf_text':True,'saves_whole_response_content_as_summary':True},
              'historical_shells':{'official':str(producer_paths[4]),'local':str(producer_paths[5]),'both_declared_max_tokens':2048},
              'interpretation':'Source and saved artifacts establish different preprocessing and actual placeholder exposure. Full historical summary responses are unavailable here; no claim that a correct later summary was discarded or that thinking alone caused any defect.'},
          'limitations':['Exact patterns identify literal template remnants and undercount other uninformative or incorrect summaries.',
              'Document-level and per-case co-occurrence counts are descriptive; they do not establish necessity, sufficiency, or a share of the 36 net wins.',
              'Annotated-page intersections are lookup aids, not verified necessary-fact effects. Each proposed path requires both traces and original-document review.',
              'Existing summaries and fixed scores are not repaired or regenerated.'],
          'inputs':{**source_hashes,str(OUT/'cohort.jsonl'):sha(OUT/'cohort.jsonl'),str(OUT/'mechanical_comparison.jsonl'):sha(OUT/'mechanical_comparison.jsonl')},'source_sha256':sha(__file__)}
    (OUT/'summary_resource_audit.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'global_counts':{m:inventory[m]['counts'] for m in METHODS},'fixed224_navigation_exposure_counts':data['fixed224_navigation_exposure_counts'],'model_or_judge_calls':0}))


if __name__=='__main__':main()
