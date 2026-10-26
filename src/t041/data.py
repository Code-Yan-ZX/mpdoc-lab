"""CPU-only question selection and exact native-source preparation for T041.

Selection sees only question, sample identity and physical PDF identity. Native
labels are transferred only after the exclusive selection receipt is durable.
No prediction, score, inference client or GPU library is used here.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from decimal import Decimal
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time


ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T041')
OUT = ROOT / 'research/results/T041'
COHORT = ROOT / 'research/results/T029/cohort.jsonl'
IDENTITIES = Path('/home/yzx/doct/artifacts/T033/inventory_v1/identity_selected_pages.jsonl')
BASELINE = ROOT / 'research/results/T029_r2/arms/r1/s1c0p0/results.jsonl'
NATIVE_LABELS = Path('/home/yzx/doct/artifacts/data/MMLongBench/samples.json')
RULE = 'T041-v1'
CALCULATION_PATTERN = (r'\b(?:difference|how (?:much|many) (?:more|less|fewer)|increase(?:d)? by|'
                       r'decrease(?:d)? by|ratio|sum of|combined (?:total|number)|average|'
                       r'percentage (?:point|change)|growth rate)\b')
# Deliberately no semantic eligibility edits: the fixed regex includes literal
# average/ratio lookups and some visual counts, which remain in the denominator.
NUMBER_PATTERN = re.compile(
    r'(?<![\w.])(?P<currency>[$€£¥]|Rs\.?\s*)?\s*'
    r'(?P<number>\(?[+\-−–]?\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+\-]?\d+)?\)?)'
    r'(?P<percent>\s*%)?(?P<scale>\s+(?:thousand|million|billion|trillion|lakh|lakhs|lac|lacs|crore|crores))?'
    r'(?!\w|\.\d)', re.I)
SCALES = {'thousand':'1000','million':'1000000','billion':'1000000000',
          'trillion':'1000000000000','lakh':'100000','lakhs':'100000',
          'lac':'100000','lacs':'100000','crore':'10000000','crores':'10000000'}


def now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):h.update(block)
    return h.hexdigest()


def rows(path):
    with Path(path).open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save_new_bytes(path, payload):
    """Exclusive, fsynced output; byte-identical local replay is harmless."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if path.read_bytes()!=payload:raise ValueError(f'Frozen output differs: {path}')
        return
    with path.open('xb') as stream:
        stream.write(payload);stream.flush();os.fsync(stream.fileno())


def save_new(path, value):
    save_new_bytes(path,canonical(value)+b'\n')


def save_rows(path, values):
    save_new_bytes(path,b''.join(canonical(value)+b'\n' for value in values))


def public_population(cohort, identities):
    """Do not return group, answer, annotations, score or old model outputs."""
    identity={row['sample_id']:row for row in identities}
    projected=[]
    for full in cohort:
        sid=full['sample_id'];item=identity[sid];inp=full['input']
        if item['doc_id']!=inp['doc_id'] or item['question']!=inp['question']:
            raise ValueError('Question/identity projection mismatch')
        projected.append(dict(sample_id=sid,dataset_index=full['dataset_index'],
                              input=dict(doc_id=inp['doc_id'],question=inp['question']),
                              question_sha256=digest(inp['question']),pdf_path=item['pdf_path'],
                              pdf_sha256=item['pdf_sha256'],
                              known_pdf_identity_anomaly=bool(item.get('known_pdf_identity_anomaly')),
                              known_anomaly_pdf_sha=bool(item.get('known_anomaly_pdf_sha'))))
    if len({r['sample_id'] for r in projected})!=len(projected):raise ValueError('Duplicate sample ID')
    return projected


def selection_key(row):
    return hashlib.sha256((RULE+row['pdf_sha256']+row['input']['question']).encode()).hexdigest()


def fixed_selection(population, *, expected_eligible=96, sizes=(4,2,32)):
    eligible=[dict(row,selection_rank=selection_key(row)) for row in population
              if re.search(CALCULATION_PATTERN,row['input']['question'],re.I)]
    if expected_eligible is not None and len(eligible)!=expected_eligible:
        raise ValueError('Fixed question-only regex population differs')
    eligible.sort(key=lambda row:(row['selection_rank'],row['sample_id']))
    selected=[];used=set();need=sum(sizes)
    for row in eligible:
        if row['pdf_sha256'] in used:continue
        used.add(row['pdf_sha256']);selected.append(row)
        if len(selected)==need:break
    if len(selected)!=need:
        raise ValueError('Fewer than38 physical PDFs; require disclosed ROOT decision before repeat-PDF selection')
    for index,row in enumerate(selected):
        row['selection_position_1based']=index+1
        row['split']='dev' if index<sizes[0] else ('interface' if index<sum(sizes[:2]) else 'formal')
    return eligible,selected


def public_identity(row):
    return {key:value for key,value in row.items() if key!='input'} | {'doc_id':row['input']['doc_id']}


def select(*, art=ART, out=OUT, cohort=COHORT, identities=IDENTITIES):
    receipt=Path(out)/'selection_receipt.json'
    if receipt.exists():return json.loads(receipt.read_text())
    population=public_population(rows(cohort),rows(identities))
    if len(population)!=1091:raise ValueError('Expected fixed1091 natural questions')
    eligible,selected=fixed_selection(population)
    # Validate actual bytes using physical identity only, before any labels.
    for row in eligible:
        if sha(row['pdf_path'])!=row['pdf_sha256']:raise ValueError('Physical PDF bytes differ from frozen identity')
    save_rows(Path(art)/'question_population.jsonl',population)
    save_rows(Path(art)/'eligible_questions.jsonl',eligible)
    save_rows(Path(art)/'selected_questions.jsonl',selected)
    save_new(Path(out)/'selection.json',dict(experiment='T041',rule=RULE,
              calculation_regex=CALCULATION_PATTERN,regex_flags='IGNORECASE',
              eligible_ids=sorted(row['sample_id'] for row in eligible),
              cases=[public_identity(row) for row in selected]))
    value=dict(experiment='T041',status='IDENTITIES_FROZEN_LABELS_NOT_OPENED',created_at_utc=now(),
               selection_method="sha256(('T041-v1'+pdf_sha256+exact_question).encode('utf-8')) ascending; first question per physical PDF",
               population_questions=len(population),eligible_questions=len(eligible),
               eligible_physical_pdfs=len({row['pdf_sha256'] for row in eligible}),
               selected_questions=len(selected),selected_physical_pdfs=len({r['pdf_sha256'] for r in selected}),
               split_counts=dict(Counter(r['split'] for r in selected)),repeat_pdf_fallback_used=False,
               known_identity_anomaly_selected_ids=[r['sample_id'] for r in selected if r['known_pdf_identity_anomaly'] or r['known_anomaly_pdf_sha']],
               excluded_for_correctness_or_labels=0,labels_accessed=False,
               sources={str(Path(p).resolve()):sha(p) for p in (cohort,identities,Path(__file__))},
               artifacts={str(Path(art)/name):sha(Path(art)/name) for name in ('question_population.jsonl','eligible_questions.jsonl','selected_questions.jsonl')},
               public_selection_path=str(Path(out)/'selection.json'),public_selection_sha256=sha(Path(out)/'selection.json'))
    save_new(receipt,value)
    return value


def check_selection(art=ART,out=OUT):
    receipt=json.loads((Path(out)/'selection_receipt.json').read_text())
    for path,expected in receipt['sources'].items():
        if sha(path)!=expected:raise ValueError('Selection source changed after freeze')
    for path,expected in receipt['artifacts'].items():
        if sha(path)!=expected:raise ValueError('Frozen question projection changed')
    if sha(receipt['public_selection_path'])!=receipt['public_selection_sha256']:
        raise ValueError('Public identity selection changed')
    selected=rows(Path(art)/'selected_questions.jsonl')
    if [public_identity(row) for row in selected]!=json.loads(Path(receipt['public_selection_path']).read_text())['cases']:
        raise ValueError('Selection identity projection mismatch')
    return receipt,selected


def frozen_page_choice(old_pages, page_count, question, page_texts):
    """Historical order first8 distinct valid physical pages, then ascending.

    No annotations are inputs. An empty legal history alone triggers fixed
    full-native BM25; broken/missing PDFs are retained prepared failures.
    """
    valid=[];invalid=[]
    for page in old_pages if isinstance(old_pages,list) else []:
        if type(page) is int and 1<=page<=page_count:
            if page not in valid:valid.append(page)
        else:invalid.append(page)
    if valid:
        return sorted(valid[:8]),dict(strategy='historical_first8_distinct_legal_then_physical_order',
                 original_pages=old_pages,distinct_legal_count=len(valid),truncated=len(valid)>8,
                 invalid_original_pages=invalid,fallback_used=False)
    return bm25_pages(question,page_texts,8),dict(strategy='full_native_BM25_top8_fallback',
                 original_pages=old_pages,distinct_legal_count=0,truncated=False,
                 invalid_original_pages=invalid,fallback_used=True)


def bm25_pages(question, page_texts, maximum):
    tokenize=lambda text:re.findall(r'[\w]+',text.casefold())
    docs=[Counter(tokenize(text)) for text in page_texts];n=len(docs)
    if not n:return []
    df=Counter(term for doc in docs for term in doc);lengths=[sum(doc.values()) for doc in docs]
    average=sum(lengths)/n or 1;query=Counter(tokenize(question));scores=[]
    for i,doc in enumerate(docs):
        score=0.
        for word,qcount in query.items():
            tf=doc[word]
            if tf:score+=qcount*math.log(1+(n-df[word]+.5)/(df[word]+.5))*tf*2.5/(tf+1.5*(.25+.75*lengths[i]/average))
        scores.append((score,i+1))
    return sorted(page for _,page in sorted(scores,key=lambda row:(-row[0],row[1]))[:maximum])


def number_value(text):
    raw=text.strip();negative=raw.startswith('(') and raw.endswith(')')
    if negative:raw=raw[1:-1]
    if '(' in raw or ')' in raw:raise ValueError('Unpaired accounting sign')
    raw=raw.replace(',','').replace('−','-').replace('–','-').replace(' ','')
    value=Decimal(raw)
    if not value.is_finite():raise ValueError('Nonfinite native number')
    if negative:value=-value
    return str(value)


def exact_offsets(text,start,end):
    return dict(char_start=start,char_end=end,utf8_start=len(text[:start].encode()),
                utf8_end=len(text[:end].encode()))


def numeric_tokens(span_id, line_id, page, text, chars, line_text):
    result=[]
    for match in NUMBER_PATTERN.finditer(text):
        start,end=match.span()
        while start<end and text[start].isspace():start+=1
        try:value=number_value(match.group('number'))
        except (ValueError,ArithmeticError):continue
        units=[]
        for name in ('currency','percent','scale'):
            if match.group(name):
                a,b=match.span(name)
                while a<b and text[a].isspace():a+=1
                while b>a and text[b-1].isspace():b-=1
                literal=text[a:b];unit=literal.rstrip('.') if name=='currency' else literal.lower()
                units.append(dict(kind=name,raw=literal,unit=unit,
                                  scale=SCALES.get(unit,'1'),verified=True,source_span_id=span_id,
                                  span_id=span_id,**exact_offsets(text,a,b)))
        boxes=[char['bbox'] for char in chars[start:end] if char.get('bbox')]
        bbox=([min(b[0] for b in boxes),min(b[1] for b in boxes),
               max(b[2] for b in boxes),max(b[3] for b in boxes)] if boxes else None)
        row=dict(token_id=f'{span_id}:n{len(result)}',raw=text[start:end],text=text[start:end],value=value,
                 page=page,page_1based=page,span_id=span_id,line_id=line_id,span_text=text,line_text=line_text,
                 bbox=bbox,unit_sources=units,**exact_offsets(text,start,end))
        if len(units)==1:row['unit_source']=units[0]
        result.append(row)
    return result


def page_index(page, page_1based):
    raw=page.get_text('rawdict');lines=[];spans=[];tokens=[]
    for bi,block in enumerate(raw.get('blocks',[])):
        if block.get('type')!=0:continue
        for li,line in enumerate(block.get('lines',[])):
            lid=f'p{page_1based}:b{bi}:l{li}'
            line_text=''.join(''.join(char['c'] for char in span['chars']) for span in line['spans'])
            line_spans=[]
            for si,span in enumerate(line['spans']):
                sid=f'{lid}:s{si}';text=''.join(char['c'] for char in span['chars'])
                entry=dict(span_id=sid,line_id=lid,page_1based=page_1based,text=text,
                           utf8_sha256=hashlib.sha256(text.encode()).hexdigest(),bbox=list(span['bbox']),
                           font=span.get('font'),size=span.get('size'),flags=span.get('flags'),
                           chars=span['chars'])
                spans.append(entry);line_spans.append(sid)
                tokens.extend(numeric_tokens(sid,lid,page_1based,text,span['chars'],line_text))
            lines.append(dict(line_id=lid,page_1based=page_1based,text=line_text,
                              bbox=list(line['bbox']),span_ids=line_spans))
    for i,line in enumerate(lines):
        line['preceding_line_id']=lines[i-1]['line_id'] if i else None
        line['following_line_id']=lines[i+1]['line_id'] if i+1<len(lines) else None
    words=[dict(word_id=f'p{page_1based}:w{i}',bbox=list(word[:4]),text=word[4],
                block_index=word[5],line_index=word[6],word_index=word[7])
           for i,word in enumerate(page.get_text('words'))]
    return dict(page_1based=page_1based,width=page.rect.width,height=page.rect.height,
                rotation=page.rotation,lines=lines,spans=spans,words=words,numeric_tokens=tokens),raw


def prompt_inventory(index):
    """Compact source-only inventory; full geometry remains in native index."""
    parts=[]
    for page in index['pages']:
        parts.append(f"PHYSICAL PAGE {page['page_1based']}")
        parts.extend(f"{span['span_id']} {span['text']}" for span in page['spans'])
        parts.append('NUMERIC REFERENCES (literal units only; unknown row/condition applicability):')
        for token in page['numeric_tokens']:
            unit=';'.join(f"{item['unit']} scale={item['scale']}" for item in token['unit_sources']) or 'unknown'
            parts.append(f"{token['token_id']} raw={token['raw']!r} value={token['value']} unit={unit}")
    return '\n'.join(parts)


def join_native_labels(selected, native_rows):
    result=[]
    for row in selected:
        native=native_rows[row['dataset_index']]
        if native['doc_id']!=row['input']['doc_id'] or native['question']!=row['input']['question']:
            raise ValueError('Official native label identity differs from frozen question')
        result.append(dict(sample_id=row['sample_id'],split=row['split'],pdf_sha256=row['pdf_sha256'],
                           question_sha256=row['question_sha256'],answer_sha256=digest(native['answer']),
                           input={key:native[key] for key in ('doc_id','question','answer','evidence_pages','answer_format','doc_type')}))
    return result


def prepare(*,art=ART,out=OUT,baseline=BASELINE,native_labels=NATIVE_LABELS,tokenizer_path=None):
    import fitz
    began=time.time();receipt,selected=check_selection(art,out)
    history={row['sample_id']:dict(input=row['input'],pages_for_qa=row['pages_for_qa']) for row in rows(baseline)}
    # This native-label read follows, and is bound to, the durable selection.
    labels=join_native_labels(selected,json.loads(Path(native_labels).read_text()))
    save_rows(Path(art)/'labels.jsonl',labels)
    adapters=[]
    for row in labels:
        native=row['input']['answer']
        serialized=native if isinstance(native,str) else json.dumps(native,ensure_ascii=False,sort_keys=True)
        adapters.append(dict(sample_id=row['sample_id'],split=row['split'],pdf_sha256=row['pdf_sha256'],
                             question_sha256=row['question_sha256'],native_answer=native,
                             native_answer_sha256=digest(native),evaluator_answer=serialized,
                             serialization='identity string' if isinstance(native,str) else 'explicit JSON serialization'))
    save_rows(Path(art)/'native_label_adapters.jsonl',adapters)
    tokenizer=None
    if tokenizer_path:
        from transformers import AutoTokenizer
        tokenizer=AutoTokenizer.from_pretrained(str(tokenizer_path),local_files_only=True,trust_remote_code=True)
    cases=[];metadata=[]
    for source in selected:
        sid=source['sample_id'];case=dict(source);case.pop('selection_rank',None)
        try:
            if sha(source['pdf_path'])!=source['pdf_sha256']:raise ValueError('PDF bytes changed')
            with fitz.open(source['pdf_path']) as document:
                old=history[sid]
                if old['input']!=source['input']:raise ValueError('Historical page identity differs')
                texts=[]
                original=old['pages_for_qa']
                if not any(type(p) is int and 1<=p<=len(document) for p in (original if isinstance(original,list) else [])):
                    texts=[page.get_text() for page in document]
                pages,choice=frozen_page_choice(original,len(document),source['input']['question'],texts)
                index=dict(experiment='T041',sample_id=sid,pdf_sha256=source['pdf_sha256'],
                           page_indexing='1-based physical PDF',pages=[],tokens={})
                images=[]
                for pno in pages:
                    page=document[pno-1];item,raw=page_index(page,pno)
                    # rawdict image bytes are not JSON; preserve raw text/geometry
                    # dictionaries exactly and bind embedded image bytes by SHA.
                    for block in raw.get('blocks',[]):
                        if isinstance(block.get('image'),bytes):
                            block['image_sha256']=hashlib.sha256(block.pop('image')).hexdigest()
                        if isinstance(block.get('mask'),bytes):
                            block['mask_sha256']=hashlib.sha256(block.pop('mask')).hexdigest()
                    rawpath=Path(art)/'native'/sid/f'p{pno}.rawdict.json'
                    save_new(rawpath,raw);item.update(rawdict_path=str(rawpath),rawdict_sha256=sha(rawpath))
                    index['pages'].append(item)
                    for token in item['numeric_tokens']:
                        if token['token_id'] in index['tokens']:raise ValueError('Duplicate source token ID')
                        index['tokens'][token['token_id']]=token
                    path=Path(art)/'images'/source['pdf_sha256']/f'p{pno}.png'
                    pix=page.get_pixmap(dpi=150,colorspace=fitz.csRGB,alpha=False)
                    save_new_bytes(path,pix.tobytes('png'))
                    images.append(dict(page_1based=pno,path=str(path),sha256=sha(path),width=pix.width,height=pix.height,
                                       dpi=150,colorspace='RGB',alpha=False,pdf_sha256=source['pdf_sha256']))
                indexpath=Path(art)/'native'/sid/'source_index.json';save_new(indexpath,index)
                inventory=prompt_inventory(index);textpath=Path(art)/'native'/sid/'model_source.txt'
                save_new_bytes(textpath,inventory.encode())
                native_tokens=len(tokenizer.encode(inventory,add_special_tokens=False)) if tokenizer else None
                case.update(total_pages=len(document),pages_for_qa=pages,page_selection=choice,images=images,
                            native_index_path=str(indexpath),native_index_sha256=sha(indexpath),
                            native_prompt_path=str(textpath),native_prompt_sha256=sha(textpath),
                            native_prompt_characters=len(inventory),native_prompt_tokens=native_tokens,
                            numeric_token_count=len(index['tokens']),prepared_status='ready')
        except Exception as error:
            case.update(prepared_status='prepared_failure',prepared_failure_type=type(error).__name__,
                        prepared_failure_reason=str(error),pages_for_qa=[],images=[])
        cases.append(case)
        public={k:v for k,v in case.items() if k not in ('input',)}
        public['doc_id']=source['input']['doc_id'];metadata.append(public)
    save_rows(Path(art)/'cases.jsonl',cases)
    save_rows(Path(out)/'cases_metadata.jsonl',metadata)
    counts=Counter(c['prepared_status'] for c in cases)
    token_counts=[c['native_prompt_tokens'] for c in cases if c.get('native_prompt_tokens') is not None]
    result=dict(experiment='T041',status='PREPARED' if counts['prepared_failure']==0 else 'PREPARED_WITH_FAILURES',
                created_at_utc=now(),preparation_seconds=time.time()-began,selection_receipt_sha256=sha(Path(out)/'selection_receipt.json'),
                counts=dict(counts),questions=len(cases),physical_pdfs=len({c['pdf_sha256'] for c in cases}),
                splits=dict(Counter(c['split'] for c in cases)),truncated_ids=[c['sample_id'] for c in cases if c.get('page_selection',{}).get('truncated')],
                fallback_ids=[c['sample_id'] for c in cases if c.get('page_selection',{}).get('fallback_used')],
                page_counts=dict(Counter(len(c['pages_for_qa']) for c in cases)),
                total_logical_pages=sum(len(c['pages_for_qa']) for c in cases),
                native_prompt_token_counts=sorted(token_counts),native_prompt_over49152_ids=[c['sample_id'] for c in cases if (c.get('native_prompt_tokens') or 0)>49152],
                native_prompt_tokenizer_path=str(tokenizer_path) if tokenizer_path else None,
                source_parse_failures=[c['sample_id'] for c in cases if c['prepared_status']!='ready'],
                labels_opened_only_after_selection_receipt=True,labels_native_types_preserved=True,
                sources={str(p):sha(p) for p in (baseline,native_labels,Path(__file__))},
                artifacts={str(Path(art)/name):sha(Path(art)/name) for name in ('cases.jsonl','labels.jsonl','native_label_adapters.jsonl')},
                cases_metadata_sha256=sha(Path(out)/'cases_metadata.jsonl'))
    save_new(Path(out)/'preparation_receipt.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('select','prepare','check'))
    parser.add_argument('--art',type=Path,default=ART);parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--tokenizer',type=Path)
    args=parser.parse_args()
    if args.command=='select':result=select(art=args.art,out=args.output)
    elif args.command=='prepare':result=prepare(art=args.art,out=args.output,tokenizer_path=args.tokenizer)
    else:
        receipt,selected=check_selection(args.art,args.output)
        result=dict(status='SELECTION_VALID',questions=len(selected),selection_receipt_sha256=sha(args.output/'selection_receipt.json'))
    print(json.dumps(result,ensure_ascii=False,sort_keys=True))


if __name__=='__main__':main()
