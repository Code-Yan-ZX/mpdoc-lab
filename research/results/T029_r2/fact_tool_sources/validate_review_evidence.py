"""Validate literal factual-review evidence against packet, wire and PDF bytes."""
from pathlib import Path
import argparse,gzip,hashlib,json

def sha_bytes(b):return hashlib.sha256(b).hexdigest()
def sha(p):return sha_bytes(Path(p).read_bytes())
def pointer(x,p):
 for key in p.split('/')[1:]:
  key=key.replace('~1','/').replace('~0','~');x=x[int(key)]if isinstance(x,list)else x[key]
 return x

def validate_review(review_path):
 review_path=Path(review_path);v=json.loads(review_path.read_text());pp=review_path.parent/'packet.json';packet=json.loads(pp.read_text())
 assert v['packet_sha256']==sha(pp),(review_path,'packet SHA')
 assert sha(packet['PDF']['path'])==packet['PDF']['sha256']
 count=0
 for e in v['evidence']:
  if 'source_path'in e:
   raw=Path(e['source_path']).read_bytes();body=gzip.decompress(raw)if e['source_path'].endswith('.gz')else raw
   assert sha_bytes(body)==e['source_sha256'],e['id']
   kind=e['kind']
   if kind=='pdf_text':text=body.decode()
   elif kind=='summary':text=json.loads(body)['pages'][str(e['page'])]['summary']
   else:
    stage='retrieval'if kind.startswith('navigation')else'qa'
    sv=packet['arms'][e['arm']]['stages'][stage]
    text=sv['actual_input_text'if kind.endswith('input')else'raw_content']
    wire=json.loads(body)
    if kind.endswith('input'):
     content=wire['messages'][0]['content'];actual=content if isinstance(content,str)else'\n'.join(x['text']for x in content if x['type']=='text')
    else:actual=wire['choices'][0]['message']['content']
    assert text==actual
   quote=e['quote'];assert sha_bytes(quote.encode())==e['quote_sha256']
   assert text.index(quote)==e['char_start']
  else:
   raw=Path(e['path']).read_bytes();assert sha_bytes(raw)==e['source_sha256'],e['id']
   body=gzip.decompress(raw)if e['path'].endswith('.gz')else raw
   if e.get('decompressed_source_sha256'):assert sha_bytes(body)==e['decompressed_source_sha256']
   text=pointer(json.loads(body),e['packetpath'])if e.get('packetpath')else body.decode()
   quote=e['exact_quote']
   if e.get('field_text_sha256'):assert sha_bytes(text.encode())==e['field_text_sha256']
   if e.get('original_source_path'):
    origin=Path(e['original_source_path']).read_bytes();origin=gzip.decompress(origin)if e['original_source_path'].endswith('.gz')else origin
    assert sha_bytes(origin)==e['original_source_sha256']
  assert quote in text,(review_path,e['id'],'quote absent');count+=1
 import fitz
 with fitz.open(packet['PDF']['path'])as pdf:
  for page in packet['PDF']['pages']:
   text=pdf.load_page(page['page']-1).get_text();p=Path(page['full_extracted_text_path'])
   assert p.read_text()==text and sha(p)==page['full_extracted_text_sha256']
 return {'sample_id':packet['sample_id'],'review_path':str(review_path),'review_sha256':sha(review_path),'packet_sha256':sha(pp),'literal_quotes':count,'PDF_pages_reextracted':len(packet['PDF']['pages']),'passed':True}

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();records=[]
 for d in sorted(a.base.iterdir()):
  if not d.is_dir():continue
  for name in ['review.json','reader_review.json']:
   f=d/name
   if f.exists():records.append(validate_review(f))
 value={'passed':True,'scope':'Literal exact quotes, immutable packet/wire fields and reextracted original PDF page text; visual interpretation is separately reviewed','no_new_API':True,'no_new_judging':True,'source_sha256':sha(__file__),'reviews':records,'literal_quotes':sum(v['literal_quotes']for v in records)}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
 print(json.dumps({'passed':True,'reviews':len(records),'quotes':value['literal_quotes'],'output':str(a.output)}))
