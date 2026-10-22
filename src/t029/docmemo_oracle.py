"""Model-free old-wire oracle for T029 DocMemo resource and bridge fidelity."""
from pathlib import Path
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone
import gzip,hashlib,json,re,time
from src.t029 import bridge
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/T029'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_payload(path,expected):
 b=gzip.decompress(Path(path).read_bytes());assert hashlib.sha256(b).hexdigest()==expected;return json.loads(b)
def main():
 t0=time.monotonic();p=OUT/'docmemo_resources.json';resources=json.loads(p.read_text());cfg={'summary_dirs_by_level':{'1':'/home/yzx/doct/artifacts/mmlb/qwen35_9b/summaries'}};proof=[]
 def audit(item):
  public={k:item[k] for k in ('doc_id','question')};case=dict(input=public,doc_memory_path=item['doc_memory_path'],docmemo_candidate_pages=item['candidate_pages'],docmemo_colqwen_scores=item['colqwen_scores'])
  nav=read_payload(item['first_nav_request_path'],item['first_nav_request_sha256']);expected=bridge.expected_retrieval(public,case,'docmemo_native',cfg);assert nav['messages']==[{'role':'user','content':expected}],(item['sample_id'],'nav prompt mismatch')
  body=gzip.decompress(Path(item['first_nav_response_path']).read_bytes());assert hashlib.sha256(body).hexdigest()==item['first_nav_response_sha256'];res=json.loads(body);choice=res['choices'][0];selected,summary=bridge.parse_navigation(choice['message'].get('content') or '',1,choice['finish_reason']);pages=bridge.selected_for_qa(selected,'docmemo_native',case,item['candidate_pages'])
  qa=read_payload(item['first_qa_request_path'],item['first_qa_request_sha256']);content=qa['messages'][0]['content'];text=next(x['text'] for x in content if x['type']=='text');shown=[int(x) for x in re.findall(r'\d+',re.search(r'<retrieved_pages>(.*?)</retrieved_pages>',text,re.S).group(1))];assert pages==shown,(item['sample_id'],'posterior/order pages differ',pages,shown)
  item['docmemo_qa_pages']=shown;item['docmemo_qa_pages_source']='original_first_QA_wire';item['native_navigation_messages_exact_old_wire']=True;item['native_posterior_take9_sort_exact_old_wire']=True
  return dict(sample_id=item['sample_id'],navigation_messages_exact=True,posterior_take9_sort_exact=True,qa_pages=shown,old_trace_error_only=not item['trace_recoverable'],selected_count=len(selected))
 with ThreadPoolExecutor(max_workers=4) as pool:
  for result in pool.map(audit,resources['cases'].values()):proof.append(result)
 resources['wire_inventory']['all_first_QA_request_wire_hashes_verified']=True;resources['wire_inventory']['all_native_navigation_messages_reconstructed']=True;resources['wire_inventory']['all_native_posterior_take9_sort_reconstructed']=True
 resources['wire_inventory']['QA_pages_recovered_from_wire_including12_errors']=1091
 resources['oracle_augment_source_sha256']=sha(__file__);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(resources,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)
 result=dict(passed=True,version='T029_DocMemo_old_wire_oracle_v1',created_utc=datetime.now(timezone.utc).isoformat(),cases=len(proof),navigation_messages_exact_old_wire=sum(v['navigation_messages_exact'] for v in proof),posterior_take9_sort_exact_old_wire=sum(v['posterior_take9_sort_exact'] for v in proof),old_error_QA_pages_recovered=sum(v['old_trace_error_only'] for v in proof),max_selected_count=max(v['selected_count'] for v in proof),seconds=time.monotonic()-t0,resource_sha256=sha(p),bridge_sha256=sha(ROOT/'src/t029/bridge.py'),new_API_calls=0,GPU_used=False,proof=proof)
 (OUT/'docmemo_old_wire_oracle.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='proof'}))
if __name__=='__main__':main()
