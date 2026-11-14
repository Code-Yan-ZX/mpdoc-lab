"""Auditable local multimodal client with exact-payload replay and bounded calls."""
from __future__ import annotations

import base64
import gzip
import io
import json
import threading
import time
from pathlib import Path

from .common import ART, OUT, append, digest, encoded, extract_json, rows, save, sha


class UnknownOutcome(RuntimeError):
    """A physical HTTP request has an unknown outcome; do not silently resend."""


class HTTPFailure(RuntimeError):
    """A received HTTP failure is structural and retains its logical call metadata."""
    def __init__(self, status_code, response):
        self.status_code = status_code
        self.response = response
        super().__init__(f'Generation HTTP {status_code}; request_id={response["request_id"]}; inspect durable response')


class API:
    def __init__(self, plan, plan_hash):
        import httpx
        self.plan,self.ph=plan,plan_hash
        self.lock=threading.RLock()
        self.http=httpx.Client(trust_env=False,timeout=300)
        self.events=rows(OUT/'generation_requests.jsonl')
        self.starts={e['request_id']:e for e in self.events if e['event']=='start'}
        self.ends={e['request_id']:e for e in self.events if e['event']=='end'}
        self.by_payload={e['payload_sha256']:rid for rid,e in self.starts.items()}
        if any(e.get('plan_sha256')!=self.ph for e in self.events):
            raise ValueError('Foreign generation journal')
        self.images_lock=threading.Lock()

    def close(self):
        self.http.close()

    def scoped(self,case,arm):
        return ScopedAPI(self,case,arm)

    def render(self,case,page):
        import fitz
        from PIL import Image
        if not 1<=page<=case['n_pages']:
            raise ValueError('Physical page out of range')
        target=ART/'images'/case['pdf_sha256']/f'p{page:04d}.png'
        with self.images_lock:
            if not target.exists():
                target.parent.mkdir(parents=True,exist_ok=True)
                with fitz.open(case['pdf_path']) as pdf:
                    pix=pdf[page-1].get_pixmap(matrix=fitz.Matrix(150/72,150/72),alpha=False)
                    image=Image.frombytes('RGB',(pix.width,pix.height),pix.samples)
                image.thumbnail((self.plan['limits']['image_long_edge'],)*2,Image.Resampling.LANCZOS)
                image.save(target)
        return target

    def parts(self,case,pages,images):
        from PIL import Image
        if images is None:
            paths=[self.render(case,int(page)) for page in pages]
            labels=[f'Physical PDF page {page} (1-based).' for page in pages]
        else:
            paths=[Path(p).resolve(strict=True) for p in images]
            if any(not p.is_relative_to(ART.resolve()) for p in paths):
                raise ValueError('Custom image must be a T061-owned artifact')
            labels=[f'Source crop {i+1}; source page metadata {pages}.' for i in range(len(paths))]
        if len(paths)>self.plan['limits']['max_images']:
            raise ValueError('Per-request image limit exceeded')
        parts,inventory=[],[]
        for path,label in zip(paths,labels):
            with Image.open(path) as opened:
                image=opened.convert('RGB')
            image.thumbnail((self.plan['limits']['image_long_edge'],)*2,Image.Resampling.LANCZOS)
            stream=io.BytesIO();image.save(stream,format='PNG');data=stream.getvalue()
            parts.extend([{'type':'text','text':label},
                          {'type':'image_url','image_url':{'url':'data:image/png;base64,'+base64.b64encode(data).decode()}}])
            inventory.append(dict(path=str(path),source_sha256=sha(path),wire_sha256=__import__('hashlib').sha256(data).hexdigest(),
                                  width=image.width,height=image.height,pixels=image.width*image.height))
        return parts,inventory

    def ask(self,case,stage,prompt,pages,images=None,max_tokens=2048,temperature=0):
        if any(k in case for k in ('answer','evidence_pages','historical_scores')):
            raise ValueError('Private label present in generation case')
        if any(type(page) is not int for page in pages):
            raise ValueError('Physical pages must be integer indices, excluding bool')
        pages=list(pages)
        if any(not 1<=page<=case['n_pages'] for page in pages):
            raise ValueError('Physical page outside PDF')
        if not 1<=max_tokens<=self.plan['limits']['max_tokens']:
            raise ValueError('Invalid generation output budget')
        image_parts,inventory=self.parts(case,pages,images)
        seed=int(digest([self.plan['seed'],case['sample_id'],stage])[:8],16) % (2**31-1)
        content=[{'type':'text','text':'Question: '+case['question']+'\n\n'+prompt}]+image_parts
        payload=dict(model=self.plan['model_alias'],messages=[
            {'role':'system','content':'Use supplied document evidence. Follow the requested JSON schema. Return one JSON object only. Do not invent sources. When answering, use a concise string answer; use Not answerable only if justified.'},
            {'role':'user','content':content}],max_tokens=max_tokens,temperature=temperature,
            seed=seed,chat_template_kwargs={'enable_thinking':False},
            response_format={'type':'json_object'})
        key=digest(payload)
        with self.lock:
            old=self.by_payload.get(key)
            if old is not None:
                end=self.ends.get(old)
                if not end or end['outcome']=='unknown':
                    raise UnknownOutcome('Prior physical request unresolved: '+str(old))
                response=json.loads(gzip.decompress(Path(end['response_path']).read_bytes()))
                if digest(response)!=end['response_sha256']:
                    raise ValueError('Cached response changed')
                if end.get('status_code',200)>=400:
                    raise HTTPFailure(end['status_code'], self.unpack(response,old,True,pages,inventory))
                return self.unpack(response,old,True,pages,inventory)
            if len(self.starts)>=self.plan['limits']['generation_http'] or time.time()>=self.plan['deadline_unix']:
                raise RuntimeError('Generation request/deadline budget exhausted')
            rid=max(self.starts,default=0)+1
            wire=ART/'wire'/f'{rid:06d}'
            wire.parent.mkdir(parents=True,exist_ok=True)
            req=wire.with_suffix('.request.json.gz')
            req.write_bytes(gzip.compress(encoded(payload),mtime=0))
            event=dict(event='start',request_id=rid,plan_sha256=self.ph,payload_sha256=key,
                       request_path=str(req),request_sha256=sha(req),sample_id=case['sample_id'],stage=stage,
                       pages=pages,images=inventory,unix=time.time(),sdk_max_retries=0)
            append(OUT/'generation_requests.jsonl',event)
            self.starts[rid]=event;self.by_payload[key]=rid
        begun=time.monotonic()
        try:
            raw=self.http.post(self.plan['endpoint']+'/chat/completions',json=payload)
        except Exception as exc:
            event=dict(event='end',request_id=rid,plan_sha256=self.ph,outcome='unknown',
                       error_type=type(exc).__name__,seconds=time.monotonic()-begun,unix=time.time())
            with self.lock:
                append(OUT/'generation_requests.jsonl',event);self.ends[rid]=event
            raise UnknownOutcome('Generation transport outcome unknown: '+str(rid)) from exc
        # Received-but-malformed output is a known protocol failure, not an
        # unknown transport result. Keep HTTP bytes even if JSON parsing fails.
        raw_path=wire.with_suffix('.response.bin.gz')
        raw_path.write_bytes(gzip.compress(raw.content,mtime=0))
        try:
            body=raw.json()
        except ValueError:
            body={'error':{'status':raw.status_code,'body':raw.text[:2000]}}
        if not isinstance(body,dict):
            body={'error':{'status':raw.status_code,'non_object_json':body}}
        response=wire.with_suffix('.response.json.gz')
        response.write_bytes(gzip.compress(encoded(body),mtime=0))
        event=dict(event='end',request_id=rid,plan_sha256=self.ph,outcome='received',status_code=raw.status_code,
                   response_path=str(response),response_sha256=digest(body),raw_response_path=str(raw_path),
                   raw_response_sha256=sha(raw_path),usage=body.get('usage'),
                   seconds=time.monotonic()-begun,unix=time.time())
        with self.lock:
            append(OUT/'generation_requests.jsonl',event);self.ends[rid]=event
        if raw.status_code>=400:
            raise HTTPFailure(raw.status_code, self.unpack(body,rid,False,pages,inventory))
        return self.unpack(body,rid,False,pages,inventory)

    @staticmethod
    def unpack(body,rid,cached,pages,inventory):
        choices=body.get('choices',[])
        choice=choices[0] if isinstance(choices,list) and choices and isinstance(choices[0],dict) else {}
        message=choice.get('message')
        text=message.get('content','') if isinstance(message,dict) else ''
        if not isinstance(text,str):
            text=''
        usage=body.get('usage')
        fields=['prompt_tokens','completion_tokens','total_tokens']
        usage_valid=(isinstance(usage,dict) and all(type(usage.get(k)) is int and usage[k]>=0 for k in fields)
                     and usage['total_tokens']==usage['prompt_tokens']+usage['completion_tokens'])
        return dict(text=text,parsed=extract_json(text),finish_reason=choice.get('finish_reason','http_error'),
                    usage=usage,usage_valid=usage_valid,request_id=rid,cached=cached,pages=pages,images=inventory)


class ScopedAPI:
    def __init__(self,parent,case,arm):
        self.parent,self.case,self.arm=parent,case,arm
        self.calls=[]

    def ask(self,case,stage,prompt,pages,images=None,max_tokens=2048,temperature=0):
        if case['sample_id']!=self.case['sample_id']:
            raise ValueError('Scoped API case mismatch')
        if len(self.calls)>=self.parent.plan['limits']['calls_per_arm_case']:
            raise RuntimeError('Per-arm physical/logical call budget exhausted')
        try:
            response=self.parent.ask(case,stage,prompt,pages,images,max_tokens,temperature)
        except HTTPFailure as exc:
            response = exc.response
            self.calls.append(dict(stage=stage,request_id=response['request_id'],cached=response['cached'],
                pages=list(pages),images=response['images'],usage=response['usage'],
                usage_valid=response['usage_valid'],outcome='received',finish_reason='http_error',
                status_code=exc.status_code))
            raise
        except UnknownOutcome:
            matches=[rid for rid,event in self.parent.starts.items()
                     if event.get('sample_id')==case['sample_id'] and event.get('stage')==stage]
            self.calls.append(dict(stage=stage,request_id=max(matches) if matches else None,
                                   cached=False,pages=list(pages),images=None,usage=None,
                                   usage_valid=False,finish_reason=None,outcome='unknown'))
            raise
        self.calls.append(dict(stage=stage,request_id=response['request_id'],cached=response['cached'],
                               pages=list(pages),images=response['images'],usage=response['usage'],
                               usage_valid=response['usage_valid'],outcome='received',
                               finish_reason=response['finish_reason']))
        return response
