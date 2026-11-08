"""Validate source graphs and seal all T056 inputs before the first request."""
from __future__ import annotations
import argparse
import base64
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.t053.common import digest, rows, save, sha
ART=Path('/home/yzx/doct/artifacts/T056')
OUT=ROOT/'research/results/T056'
ARMS=['A','B','G','C']
RELATIONS={'row_header_of','column_header_of','legend_of','scope_of'}
GENERATION=dict(model='docmemo-model',max_tokens=4096,temperature=.1,top_p=.001,
 repetition_penalty=1.05,chat_template_kwargs=dict(enable_thinking=False),stream=False,n=1)
PROMPT='''Answer the question using the supplied original document page images and extracted text.
Question: {question}
Physical PDF pages shown in image order: {pages}
Native extracted text, which may be incomplete; also inspect the original images:
{text}
{supplement}
This is a single reading call. Return exactly one terminal tag:
<answer>your concise answer</answer>
or, if the supplied evidence is insufficient,
<not_answerable>Not answerable</not_answerable>.
Preserve the question's entity, year, scope and requested units.
Do not request navigation or more pages. Do not output scratchpad or analysis tags.
'''

def center(b): return ((b[0]+b[2])/2,(b[1]+b[3])/2)

def in_box(b,outer):
    x,y=center(b);return outer[0]<=x<=outer[2] and outer[1]<=y<=outer[3]

def valid_box(b,width,height):
    return (isinstance(b,list) and len(b)==4 and all(type(v) in (int,float) and math.isfinite(v) for v in b)
            and 0<=b[0]<b[2]<=width and 0<=b[1]<b[3]<=height)

def source_graph(case,packet,annotation,review):
    if annotation['sample_id']!=case['sample_id'] or review['sample_id']!=case['sample_id']:
        raise ValueError('Source identity differs')
    if review['annotation_sha256']!=sha(ART/'annotations'/f"{case['sample_id']}.json"):
        raise ValueError('Review refers to another annotation version')
    if annotation['status'] not in ('certified','unknown') or review['status'] not in ('approved','reject'):
        raise ValueError('Unknown source status')
    if review['status']=='approved' and review.get('issues'):
        raise ValueError('Approved review contains unresolved source issues')
    if annotation['status']=='unknown' or review['status']=='reject':
        return [],[],dict(status='unknown',reason=annotation.get('reason',''),review_status=review['status'])
    pages={p['page']:p for p in packet['pages']}; nodes={}; edges=[]; provenance=[]
    if not annotation.get('objects'):raise ValueError('Certified graph has no objects')
    for objno,obj in enumerate(annotation['objects']):
        page=pages[obj['page']]
        if not valid_box(obj['bbox'],page['width'],page['height']):raise ValueError('Invalid object box')
        source={w['id']:dict(w,page=obj['page'],origin='native') for w in page['words'] if in_box(w['bbox'],obj['bbox'])}
        manual=obj.get('manual_nodes',[])
        for node in manual:
            if set(node)-{'id','text','bbox'} or not node['text'].strip() or not valid_box(node['bbox'],page['width'],page['height']):
                raise ValueError('Invalid manual source node')
            if not in_box(node['bbox'],obj['bbox']) or node['id'] in source:raise ValueError('Invalid manual node identity/location')
            source[node['id']]=dict(node,page=obj['page'],origin='manual')
        mapping={w:digest(['T056-node',case['sample_id'],objno,w])[:14] for w in source}
        for source_id,word in source.items():
            opaque=mapping[source_id]
            if opaque in nodes:raise ValueError('Duplicate opaque node')
            nodes[opaque]=dict(id=opaque,text=word['text'],bbox=word['bbox'],page=word['page'],object=objno)
            provenance.append(dict(id=opaque,source_id=source_id,origin=word['origin'],object=objno,page=word['page']))
        for edge in obj.get('edges',[]):
            if set(edge)!={'relation','labels','values'} or edge['relation'] not in RELATIONS:
                raise ValueError('Forbidden source-edge field or relation')
            if not edge['labels'] or not edge['values'] or any(x not in source for x in edge['labels']+edge['values']):
                raise ValueError('Edge refers outside complete object nodes')
            if len(set(edge['labels']))!=len(edge['labels']) or len(set(edge['values']))!=len(edge['values']):
                raise ValueError('Duplicate source edge endpoint')
            if set(edge['labels'])&set(edge['values']):raise ValueError('Self relation')
            edges.append(dict(relation=edge['relation'],labels=[mapping[x] for x in edge['labels']],
                              values=[mapping[x] for x in edge['values']]))
    if not edges:raise ValueError('Certified graph has no relations')
    edges={digest(e):e for e in edges}
    # Opaque IDs follow source-independent hash order; short IDs and columnar
    # serialization avoid spending context on repeated JSON keys/hash strings.
    compact={old:'n'+format(i,'03x') for i,old in enumerate(sorted(nodes))}
    result=[dict(nodes[k],id=compact[k]) for k in sorted(nodes)]
    relations=[dict(relation=edges[k]['relation'],labels=[compact[x] for x in edges[k]['labels']],
                    values=[compact[x] for x in edges[k]['values']]) for k in sorted(edges)]
    provenance=[dict(p,id=compact[p['id']]) for p in provenance]
    return result,relations,dict(status='certified',nodes=len(result),edges=len(edges),
         origins=dict(Counter(p['origin'] for p in provenance)),provenance=provenance,
         objects=len(annotation['objects']),review_status=review['status'])

NUMBER=re.compile(r'^[\s$€£¥+−–\-()]*\d[\d,.]*(?:[%a-zA-Z]*)[\s)]*$')
YEAR=re.compile(r'^(?:19|20)\d\d[,.]?$')

def geometric_edges(nodes):
    """Fixed ordinary spatial baseline, using exactly the same source nodes.

    For every numeric token, take nearby same-row nonnumeric context and
    the nearest aligned above/below label line (including year labels).
    No oracle relation or model outcome is accessed.
    """
    edges=[]
    for v in nodes:
        if not NUMBER.fullmatch(v['text'].strip()):continue
        vx,vy=center(v['bbox']);vh=v['bbox'][3]-v['bbox'][1];vw=v['bbox'][2]-v['bbox'][0]
        candidates=[n for n in nodes if n['id']!=v['id'] and n['page']==v['page'] and n['object']==v['object']
                    and (not NUMBER.fullmatch(n['text'].strip()) or YEAR.fullmatch(n['text'].strip()))]
        row=[n for n in candidates if abs(center(n['bbox'])[1]-vy)<=max(vh,n['bbox'][3]-n['bbox'][1])*.65]
        left=[n for n in row if center(n['bbox'])[0]<vx]
        side=left or [n for n in row if center(n['bbox'])[0]>vx]
        side=sorted(side,key=lambda n:abs(center(n['bbox'])[0]-vx))[:12]
        if side:
            edges.append(dict(relation='row_header_of',labels=[n['id'] for n in sorted(side,key=lambda n:center(n['bbox'])[0])],values=[v['id']]))
        aligned=[n for n in candidates if abs(center(n['bbox'])[0]-vx)<=max(vw,n['bbox'][2]-n['bbox'][0],12)*.7
                 and abs(center(n['bbox'])[1]-vy)>max(vh,n['bbox'][3]-n['bbox'][1])*.65]
        if aligned:
            nearest=min(aligned,key=lambda n:(abs(center(n['bbox'])[1]-vy),n['id']))
            ny=center(nearest['bbox'])[1]
            line=[n for n in aligned if abs(center(n['bbox'])[1]-ny)<=max(vh,n['bbox'][3]-n['bbox'][1])*.65]
            line=sorted(line,key=lambda n:(abs(center(n['bbox'])[0]-vx),n['id']))[:6]
            edges.append(dict(relation='column_header_of',labels=[n['id'] for n in sorted(line,key=lambda n:center(n['bbox'])[0])],values=[v['id']]))
    unique={digest(e):e for e in edges}
    return [unique[k] for k in sorted(unique)]

def supplement(nodes,edges):
    if not nodes:return ''
    return ('Source-local atomic words and numbers, with original PDF-point coordinates. '
            'The list includes competing labels and values; use the images to resolve meaning. '
            'All labels/values in a relation are node IDs. row_header_of/column_header_of/legend_of/scope_of '
            'describe source correspondence, and multiple relations can jointly describe a value. '
            'Check correspondence against the original image.\n'+
            json.dumps(dict(node_columns=['id','physical_page','object','bbox_pdf_points','text'],
                nodes=[[n['id'],n['page'],n['object'],n['bbox'],n['text']] for n in nodes],
                relation_columns=['relation','labels','values'],
                relations=[[e['relation'],e['labels'],e['values']] for e in edges]),
                ensure_ascii=False,separators=(',',':'))+'\n')

def capacity(records,cases):
    """CPU text tokens + saved processor resize geometry; no model forward."""
    import jinja2
    import tokenizers
    from PIL import Image
    model=Path('/home/yzx/doct/artifacts/models/Qwen3.5-9B')
    tokenizer=tokenizers.Tokenizer.from_file(str(model/'tokenizer.json'))
    env=jinja2.Environment(trim_blocks=True,lstrip_blocks=True,extensions=['jinja2.ext.loopcontrols'])
    def fail(message):raise ValueError(message)
    env.globals['raise_exception']=fail
    template=env.from_string((model/'chat_template.jinja').read_text())
    config=json.loads((model/'preprocessor_config.json').read_text())
    factor=config['patch_size']*config['merge_size'];images={}
    for case in cases:
        packet=json.loads(Path(case['packet']).read_text());counts=[]
        for pg in packet['pages']:
            with Image.open(pg['image']) as im:w,h=im.size
            hh,ww=round(h/factor)*factor,round(w/factor)*factor
            if hh*ww>config['size']['longest_edge']:
                beta=math.sqrt(h*w/config['size']['longest_edge'])
                hh=max(factor,math.floor(h/beta/factor)*factor);ww=max(factor,math.floor(w/beta/factor)*factor)
            elif hh*ww<config['size']['shortest_edge']:
                beta=math.sqrt(config['size']['shortest_edge']/(h*w))
                hh=math.ceil(h*beta/factor)*factor;ww=math.ceil(w*beta/factor)*factor
            counts.append(hh*ww//factor**2)
        images[case['sample_id']]=counts
    receipts=[]
    for r in records:
        rendered=template.render(messages=r['payload']['messages'],add_generation_prompt=True,
                                 enable_thinking=False,tools=None,add_vision_id=False)
        visual=images[r['sample_id']]
        expected=len(tokenizer.encode(rendered,add_special_tokens=False).ids)+sum(visual)-len(visual)
        if expected+GENERATION['max_tokens']+512>65536:
            raise ValueError('CPU context capacity margin failed '+r['sample_id']+'/'+r['arm'])
        receipts.append(dict(sample_id=r['sample_id'],arm=r['arm'],input_tokens=expected,
                             visual_tokens=visual,reserved_output_tokens=GENERATION['max_tokens'],margin_tokens=512))
    return dict(status='PASS',method='saved tokenizer/chat template plus saved image resize geometry; 512-token margin',
                actual_usage_to_be_crosschecked_after_generation=True,requests=receipts,
                maximum_input_tokens=max(r['input_tokens'] for r in receipts)),[model/n for n in
                ('tokenizer.json','chat_template.jinja','preprocessor_config.json')]

def build():
    if (OUT/'plan.json').exists():raise RuntimeError('Already frozen')
    if (OUT/'generation_requests.jsonl').exists():raise RuntimeError('Cannot change inputs after dispatch')
    cases=rows(ART/'public_cases.jsonl');records=[];metadata=[];manifest={}
    for case in cases:
        sid=case['sample_id'];packet_path=Path(case['packet']);packet=json.loads(packet_path.read_text())
        if (packet['sample_id']!=sid or packet['pdf_sha256']!=case['pdf_sha256']
                or packet['question']!=case['input']['question']
                or [p['page'] for p in packet['pages']]!=case['pages']):
            raise ValueError('Packet identity/question/physical image order differs from frozen case')
        annotation_path=ART/'annotations'/f'{sid}.json';review_path=ART/'source_reviews'/f'{sid}.json'
        annotation=json.loads(annotation_path.read_text());review=json.loads(review_path.read_text())
        nodes,certified,meta=source_graph(case,packet,annotation,review)
        geom=geometric_edges(nodes)
        text='\n\n'.join(f"Physical page {p['page']}:\n"+' '.join(w['text'] for w in p['words']) for p in packet['pages'])
        images=[];hashes=[]
        for pg in packet['pages']:
            path=Path(pg['image']);actual=sha(path)
            if actual!=pg['image_sha256']:raise ValueError('Original PNG changed')
            hashes.append(actual);manifest[str(path)]=actual
            images.append(dict(type='image_url',image_url=dict(url='data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode())))
        payload_hashes={};supplement_hashes={}
        for arm in sorted(ARMS,key=lambda a:digest(['T056-arm-order',20261108,sid,a])):
            extra='' if arm=='A' else supplement(nodes,certified if arm=='C' else geom if arm=='G' else [])
            content=[dict(type='text',text=PROMPT.format(question=case['input']['question'],pages=case['pages'],text=text,supplement=extra)),*images]
            payload=dict(GENERATION,seed=case['seed'],messages=[dict(role='user',content=content)])
            payload_hashes[arm]=digest(payload);supplement_hashes[arm]=digest(extra)
            info=dict(pages=case['pages'],image_sha256=hashes,source_status=meta['status'],
                      nodes=len(nodes) if arm!='A' else 0,relations=len(certified) if arm=='C' else len(geom) if arm=='G' else 0,
                      oracle_reference_pages=True,oracle_objects_and_nodes=arm!='A' and bool(nodes),
                      oracle_edges=arm=='C' and bool(certified),node_payload_sha256=digest(nodes) if arm!='A' else None)
            records.append(dict(sample_id=sid,arm=arm,split=case['split'],payload=payload,info=info))
        metadata.append(dict(sample_id=sid,split=case['split'],pdf_sha256=case['pdf_sha256'],
                             source=meta,payload_sha256=payload_hashes,supplement_sha256=supplement_hashes,
                             geometric_edges=len(geom),certified_edges=len(certified)))
        for p in [packet_path,annotation_path,review_path,Path(case['pdf_path'])]:manifest[str(p)]=sha(p)
    payload_path=ART/'payloads.jsonl'
    capacity_receipt,model_resources=capacity(records,cases)
    save(OUT/'capacity_preflight.json',capacity_receipt)
    with payload_path.open('x') as f:
        for record in records:f.write(json.dumps(record,ensure_ascii=False,separators=(',',':'))+'\n')
    save(OUT/'input_inventory.json',dict(cases=metadata,logical_requests=len(records),
        physical_payloads=len({digest(r['payload']) for r in records}),
        certified_formal=sum(r['source']['status']=='certified' and r['split']=='formal' for r in metadata),
        annotation_manual_nodes=sum(r['source'].get('origins',{}).get('manual',0) for r in metadata)))
    paths=[Path(__file__),ROOT/'scripts/t056_prepare.py',ROOT/'scripts/t056_analyze.py',
       ROOT/'src/t056/runtime.py',ROOT/'src/t056/test_runtime.py',ROOT/'src/t056/test_build.py',
       ROOT/'src/t034/data.py',ROOT/'src/t053/runtime.py',ROOT/'src/t053/common.py',ROOT/'src/t053/judge.py',ROOT/'src/t021_revision/response.py',
       ROOT/'evaluation/evaluate_responses.py',ROOT/'research/protocols/T056_visual_correspondence_pilot.md',
       OUT/'selection.json',OUT/'input_inventory.json',OUT/'capacity_preflight.json',
       ART/'public_cases.jsonl',payload_path,*model_resources]
    manifest.update({str(p):sha(p) for p in paths})
    selection=json.loads((OUT/'selection.json').read_text());anchor=selection['unix']
    plan=dict(experiment='T056',created_unix=time.time(),deadline_unix=anchor+8*3600,
        service_deadline_unix=time.time()+4*3600,judge_deadline_unix=anchor+8*3600,
        arms=ARMS,split_order=['smoke','formal'],smoke_gate=dict(split='smoke',min_valid_terminal=7),
        public_cases_path=str(ART/'public_cases.jsonl'),cases_path=str(ART/'cases.jsonl'),payloads_path=str(payload_path),
        manifest=manifest,private_manifest={str(ART/'cases.jsonl'):sha(ART/'cases.jsonl')},
        endpoint='http://127.0.0.1:8056/v1/chat/completions',service=dict(gpu=0,port=8056,memory=.47),
        max_generation_requests=110,limits=dict(judge_http=220),generation=GENERATION,
        bootstrap_seed=20261108,comparison='oracle relation-information mechanism pilot, not trained/end-to-end method',
        historical_benchmark_exposure=True)
    save(OUT/'plan.json',plan)
    save(OUT/'freeze.json',dict(unix=time.time(),plan_sha256=sha(OUT/'plan.json'),manifest_entries=len(manifest),
                              no_generation_dispatched=not (OUT/'generation_requests.jsonl').exists()))
    print(json.dumps(dict(prepared=len(cases),requests=len(records),plan_sha256=sha(OUT/'plan.json'))))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['build']);a=p.parse_args();build()
