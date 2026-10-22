"""Literal-source evidence helpers for the frozen T029 case reviews."""
from pathlib import Path
import gzip,hashlib,json
BASE=Path('/home/yzx/doct/artifacts/T029_r2/mechanism_packets')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
class Review:
 def __init__(self,sid):
  self.sid=sid;self.path=BASE/sid/'packet.json';self.packet=json.loads(self.path.read_text());self.evidence=[]
 def text(self,kind,arm=None,page=None,summary_level=None,stage=None):
  x=self.packet
  if kind=='pdf_text':
   v=next(v for v in x['PDF']['pages']if v['page']==page);p=Path(v['full_extracted_text_path']);assert sha(p)==v['full_extracted_text_sha256'];return p.read_text(),str(p),sha(p),'full_extracted_text'
  if kind=='summary':
   v=x['summaries'][str(summary_level)];assert sha(v['path'])==v['sha256'];return v['original_content']['pages'][str(page)]['summary'],v['path'],v['sha256'],f'pages[{page}].summary'
  stage=stage or ('retrieval'if kind.startswith('navigation')else'qa');v=x['arms'][arm]['stages'][stage];inp=kind.endswith('input')or kind=='QA_input';spec=v['request_wire'if inp else'response_wire'];body=gzip.decompress(Path(spec['path']).read_bytes());assert hashlib.sha256(body).hexdigest()==spec['sha256'];return v['actual_input_text'if inp else'raw_content'],spec['path'],spec['sha256'],'decoded message text'
 def quote(self,kind,quote,**kwargs):
  text,p,h,coordinate=self.text(kind,**kwargs);assert quote in text,(self.sid,kind,kwargs,quote)
  v=dict(id='E'+str(len(self.evidence)+1),kind=kind,source_path=p,source_sha256=h,source_coordinate=coordinate,quote=quote,quote_sha256=hashlib.sha256(quote.encode()).hexdigest(),char_start=text.index(quote),**kwargs);self.evidence.append(v);return v['id']
 def around(self,kind,needle,before=0,after=220,**kwargs):
  text,_,_,_=self.text(kind,**kwargs);start=text.index(needle);return self.quote(kind,text[max(0,start-before):min(len(text),start+len(needle)+after)],**kwargs)
 def write(self,findings,contrasts,unsupported,failures,**extra):
  x=self.packet;v=dict(sample_id=self.sid,packet_path=str(self.path),packet_sha256=sha(self.path),status='reviewed',question=x['input']['question'],PDF_path=x['PDF']['path'],PDF_sha256=x['PDF']['sha256'],primary_scores={a:x['arms'][a]['existing_judgment']['score']for a in ['s1c1p0','s0c0p0','docmemo_native']},factual_findings=findings,factor_contrasts=contrasts,unsupported=unsupported,failure_paths=failures,evidence=self.evidence,new_API_calls=0,new_judge_calls=0,judge_scores_modified=False,**extra);p=self.path.parent/'review.json';p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n');return str(p)
