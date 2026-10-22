"""Lossless paragraph presentation of original B review responses, with source hashes."""
import hashlib,json,sys
from pathlib import Path
for sid in sys.argv[1:]:
 p=json.loads((Path('/home/yzx/doct/artifacts/T025/packets')/(sid+'.json')).read_text())
 print('\nCASE '+sid+' '+json.dumps(p['case']['input'],ensure_ascii=False))
 for m in ['sd','sdp']:
  v=p['methods'][m];r=v['result_v2'];print(m,json.dumps({'pages':r['pages_for_qa'],'candidates':r['candidates'][0]['candidates'],'final':r['predicted_answer'],'status':r['execution_status'],'reason':r['final_extraction']['reason'],'finish':r.get('final_finish_reason')},ensure_ascii=False))
  for e in v['events']:
   if e['event'] not in ['retrieval_raw','qa_raw']:continue
   raw=e.get('raw_content') or '';print(e['event'])
   if len(raw)<15000:print(raw);continue
   unique=[];seq=[]
   for part in raw.split('\n\n'):
    if part not in unique:unique.append(part)
    seq.append(unique.index(part))
   assert '\n\n'.join(unique[i] for i in seq)==raw
   print(json.dumps({'lossless_paragraph_read':True,'raw_sha256':hashlib.sha256(raw.encode()).hexdigest(),'sequence':seq,'unique_paragraphs':len(unique)}))
   for i,part in enumerate(unique):print(f'EXACT PARAGRAPH {i} x{seq.count(i)}\n'+part)
