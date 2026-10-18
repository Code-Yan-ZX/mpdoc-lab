"""Read-only execution/PDF evidence audit after the primary advantage gate."""
import ast
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import re

import pymupdf

from src.t018.study import ROOT,OUT,SOURCES,read,write,sha,key

ART=Path('/home/yzx/doct/artifacts')
LEG_SUM=ART/'mmlb/qwen35_9b/summaries'
OFF_SUM=ART/'SimpleDoc/outputs/qwen35_9b/summaries'


def old_pages(raw):
    start,end=raw.find('<selected_pages>'),raw.find('</selected_pages>')
    return [int(x) for x in re.findall(r'\d+',raw[start+16:end])] if start>=0 else []


def final_pages(raw):
    # Only tag occurrence changes; number extraction remains the original regex.
    after=raw.rsplit('</think>',1)[-1]
    matches=re.findall(r'<selected_pages>(.*?)</selected_pages>',after,re.S)
    return [int(x) for x in re.findall(r'\d+',matches[-1])] if matches else []


def doc_summary(raw):
    a,b=raw.find('<document_summary>'),raw.find('</document_summary>')
    return raw[a+18:b].strip() if a>=0 and b>=0 else ''


def records(path):
    output=[]; current=None
    for lineno,line in enumerate(Path(path).open(),1):
        try: row=json.loads(line)
        except ValueError:row=None
        if isinstance(row,dict) and 'answer' in row and 'evidence_pages' in row:
            current=dict(input=row,raw_retrievals=[],image_counts=[],qa_results=[],start_line=lineno)
            output.append(current)
        if current is None:continue
        if isinstance(row,dict) and 'final_answer' in row and 'response_type' in row:
            current['qa_results'].append(row)
        m=re.search(r'Retrieved (\d+) images for doc_id:',line)
        if m:current['image_counts'].append(int(m.group(1)))
        pos=line.find('ChatCompletionMessage(')
        if pos>=0:
            try:
                node=ast.parse(line[pos:].strip(),mode='eval').body
                content=ast.literal_eval(next(k.value for k in node.keywords if k.arg=='content'))
                if isinstance(content,str):current['raw_retrievals'].append(dict(raw=content,line=lineno))
            except (ValueError,SyntaxError,StopIteration):pass
    return output


def main():
    assert read(OUT/'gate.json')['pass_to_attribution']
    aligned={n:read(OUT/f'inputs/{n}.jsonl') for n in SOURCES}
    counts={}
    for doc_id in sorted({r['input']['doc_id'] for r in aligned['legacy']}):
        with pymupdf.open(ROOT/'data/MMLongBench/documents'/doc_id) as pdf:counts[doc_id]=len(pdf)
    log_paths={'legacy':[ROOT/'research/results/T002/logs/full_R2.log'],
        'official':[ROOT/'research/results/T003/logs'/f for f in ['sd_official.log','shard1.log','shard2.log','shard3.log']]}
    matches={}; all_log_sources={}
    for name,paths in log_paths.items():
        by_key=defaultdict(list)
        for p in paths:
            all_log_sources[str(p.relative_to(ROOT))]=sha(p)
            for record in records(p):
                by_key[key(record['input'])].append((p,record))
        match_rows=[]
        for row in aligned[name]:
            found=[]
            for path,event in by_key[key(row)]:
                qa_match=any(x['final_answer']==row.get('final_answer') for x in event['qa_results'])
                for raw in event['raw_retrievals']:
                    if old_pages(raw['raw'])==row['relevant_pages'] and doc_summary(raw['raw'])==row['document_summary']:
                        found.append(dict(path=str(path.relative_to(ROOT)),line=raw['line'],
                            raw=raw['raw'],raw_sha256=hashlib.sha256(raw['raw'].encode()).hexdigest(),
                            image_counts=event['image_counts'],qa_final_matches_saved=qa_match))
            unique={r['raw_sha256']:r for r in found}
            verified=[r for r in unique.values() if r['qa_final_matches_saved']]
            chosen=verified[0] if len(verified)==1 else next(iter(unique.values())) if len(unique)==1 else None
            match_rows.append(dict(sample_id=row['sample_id'],doc_id=row['input']['doc_id'],
                n_matched_events=len(found),n_distinct_raw=len(unique),
                n_distinct_raw_with_qa_match=len(verified),chosen=chosen))
        matches[name]={r['sample_id']:r for r in match_rows}
        write(OUT/f'history/{name}_raw_matches.jsonl',match_rows)
    audit={}
    per_sample=[]
    for name in ('legacy','official'):
        hist=Counter()
        for row in aligned[name]:
            pages=row['relevant_pages']; qa=pages[:9] if name=='legacy' else pages
            total=counts[row['input']['doc_id']]
            images=sorted(set(p for p in qa if 1<=p<=total))
            invalid=any(p<1 or p>total for p in qa)
            raw=matches[name][row['sample_id']]['chosen']
            hist.update(dict(samples=1,duplicates=len(pages)!=len(set(pages)),
                invalid_pages=any(p<1 or p>total for p in pages),list_gt30=len(pages)>30,
                qa_label_order_differs=qa!=images,qa_text_all_empty_due_invalid_index=invalid,
                unique_historical_raw=raw is not None,
                raw_with_qa_final_match=bool(raw and raw['qa_final_matches_saved']),
                first_vs_final_parser_changed=bool(raw and old_pages(raw['raw'])!=final_pages(raw['raw']))))
            per_sample.append(dict(sample_id=row['sample_id'],system=name,saved_pages=pages,
                qa_requested_labels=qa,renderer_source_predicted_pages=images,
                raw_match=bool(raw),raw_qa_match=bool(raw and raw['qa_final_matches_saved']),
                logged_image_counts=raw['image_counts'] if raw else None,
                final_parser_pages=final_pages(raw['raw']) if raw else None,
                qa_usage=None,qa_finish_reason=None,actual_historical_payload=None))
        audit[name]=dict(counters=dict(hist),source_note='Page/image sets reconstructed from verified saved list and wrapper source; original image payload/usage/finish missing. Image counts are log evidence only.')
    write(OUT/'history/per_sample.jsonl',per_sample)
    # A prospective validation pool, selected solely from raw/input defects, no labels.
    discovery=read(OUT/'cases.json')['cases']
    discovery_docs={c['selections'][0]['doc_id'] for c in discovery}
    pool=[]
    for row in aligned['official']:
        sid=row['sample_id']; match=matches['official'][sid]['chosen']
        if not match or not match['qa_final_matches_saved']:continue
        if row['input']['doc_id'] in discovery_docs:continue
        old,new=old_pages(match['raw']),final_pages(match['raw'])
        total=counts[row['input']['doc_id']]
        old_render=sorted(set(p for p in old if 1<=p<=total))
        new_render=sorted(set(p for p in new if 1<=p<=total))
        if old==new or not new_render or max(len(old_render),len(new_render))>13:continue
        legacy=matches['legacy'][sid]['chosen']
        pool.append(dict(sample_id=sid,doc_id=row['input']['doc_id'],old_pages=old,
            final_pages=new,old_rendered=old_render,new_rendered=new_render,
            source=match,legacy_parser_changed=(old_pages(legacy['raw'])!=final_pages(legacy['raw'])) if legacy else None))
    write(OUT/'history/parser_validation_candidates.jsonl',pool)
    # Cases inspect annotated pages and requested page constraints; visual panels
    # are rendered from original PDFs, never from a cached model screenshot.
    case_rows=[]
    images_dir=ART/'T018/case_images'; images_dir.mkdir(parents=True,exist_ok=True)
    for case in discovery:
        sid=case['sample_id']; i=int(sid[5:]); sample=aligned['legacy'][i]['input']; doc_id=sample['doc_id']
        pdf_path=ROOT/'data/MMLongBench/documents'/doc_id
        inspected=list(sample['evidence_pages'])
        explicit=[int(x) for x in re.findall(r'(?i)page[s]?\s+(\d+)',sample['question'])]
        inspected+=explicit
        if 'last page' in sample['question'].lower():inspected.append(counts[doc_id])
        if not inspected:
            inspected=aligned['legacy'][i]['relevant_pages'][:2]+aligned['official'][i]['relevant_pages'][:2]
        inspected=sorted(set(p for p in inspected if 1<=p<=counts[doc_id]))[:6]
        text={}; panels=[]
        with pymupdf.open(pdf_path) as pdf:
            for p in inspected:
                page=pdf[p-1];text[str(p)]=page.get_text()
                target=images_dir/f'{sid}_p{p}.png'
                page.get_pixmap(matrix=pymupdf.Matrix(1.2,1.2)).save(target)
                panels.append(dict(page=p,path=str(target),sha256=sha(target)))
        details={}
        for name in SOURCES:
            r=aligned[name][i]
            qa=r['relevant_pages'][:9] if name=='legacy' else r['relevant_pages']
            details[name]=dict(prediction=r['final_answer'],document_summary=r['document_summary'],
                saved_pages=r['relevant_pages'],reconstructed_qa_labels=qa,
                reconstructed_images=sorted(set(p for p in qa if 1<=p<=counts[doc_id])),
                raw_match=matches.get(name,{}).get(sid),
                source_status='source+raw/log match when present; original HTTP image payload unknown' if name!='docmemo' else 'saved output; DocMemo pages_for_qa require separate trace binding')
        case_rows.append(dict(sample_id=sid,input=sample,pdf_path=str(pdf_path),pdf_sha256=sha(pdf_path),
            physical_pdf_pages=counts[doc_id],inspected_pages=inspected,source_page_text=text,
            images=panels,systems=details,not_a_new_accuracy_label=True,
            alternative_evidence_note='These inspected pages are not an exhaustive absence proof. Annotation absence alone is not fact absence.'))
    write(OUT/'history/case_sources.json',dict(cases=case_rows))
    audit.update(log_sources_sha256=all_log_sources,
        parser_validation_candidates=len(pool),candidate_documents=len({r['doc_id'] for r in pool}),
        discovery_documents=sorted(discovery_docs),case_count=len(case_rows),
        configuration=dict(legacy_retrieval_max_tokens=4096,official_retrieval_max_tokens=32768,
            common_qa_max_tokens=2048,common_dpi=150,legacy_cap=9,official_wrapper_cap=None,
            common_extract_text=True,qa_thinking_explicit=False,
            legacy_context_source_report=32768,official_context_source_report=65536,
            actual_historical_context_per_request=None),
        unknown_fields=['original QA raw completion','QA usage','QA finish_reason','original HTTP multimodal payload','exact historical per-request context usage'],
        parser_factor='first opening/closing tag vs final complete tag after last </think>; same digit regex; held retrieval raw and document summary',
        summary_sources={name:dict(path=str(path),files=len(list(path.glob('*.json')))) for name,path in [('legacy',LEG_SUM),('official',OFF_SUM)]})
    write(OUT/'history/audit.json',audit)
    print(json.dumps({k:v for k,v in audit.items() if k not in ('discovery_documents','log_sources_sha256')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
