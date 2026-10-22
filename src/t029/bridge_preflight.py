"""No-network request-construction and factor-wiring checks for T029 bridge."""
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
from unittest.mock import patch
from io import BytesIO
import base64,itertools,sys
import copy,hashlib,json
from src.t029 import bridge,runner
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/T029'
def malformed_selection_regression(public,cfg):
 # A three-page PDF against five embedding scores exercises the resource
 # mismatch independently of image geometry, text, and assessment prompts.
 from PIL import Image
 def png(page,size):
  stream=BytesIO();Image.new('RGB',size,(page,42,10)).save(stream,format='PNG');return stream.getvalue()
 class PDF:
  page_count=3
  def __enter__(self):return self
  def __exit__(self,*args):pass
  def __getitem__(self,index):return SimpleNamespace(get_pixmap=lambda dpi:SimpleNamespace(tobytes=lambda fmt:png(index+1,(4,3))))
 fake_fitz=SimpleNamespace(open=lambda path:PDF())
 fake_dm=SimpleNamespace(extract_page_texts=lambda path,pages:[f'Page {p} fixture text' for p in pages],render_pages_base64=lambda path,pages,dpi:[base64.b64encode(png(p,(2,2))).decode() for p in pages])
 case={'docmemo_colqwen_scores':[.1,.2,.3,.4,.5]};raw=[1,1,0,2,2,0,1,2,0,3];records=[]
 with patch.dict(sys.modules,{'fitz':fake_fitz}),patch.object(bridge,'_docmemo_pdf',return_value=fake_dm):
  for o in (0,1):
   selected=bridge.selected_for_qa(raw,f'c0n0o{o}q0',case,[]);expected=[1,2] if o==0 else [1,1,1,2,2,2,3];by_ta={}
   for t,i,a in itertools.product((0,1),repeat=3):
    # Constructor factors are frozen per arm; O0 is a synthetic fixture only.
    arm=f'qa_t{t}i{i}a{a}';real_factors=bridge.factors
    with patch.object(bridge,'factors',side_effect=lambda value,rf=real_factors,o=o:dict(rf(value),O=o)):
     qa=bridge.build_qa(public,selected,'synthetic summary',arm,cfg)
    assert qa['pages']==expected,(o,t,i,a,qa['pages'],expected)
    images=[part for part in qa['content'] if part['type']=='image_url'];assert len(images)==len(expected)
    for part,page in zip(images,expected):
     with Image.open(BytesIO(base64.b64decode(part['image_url']['url'].split(',',1)[1]))) as image:assert image.convert('RGB').getpixel((0,0))==(page,42,10)
    key=(t,a);text=[part for part in qa['content'] if part['type']=='text']
    if key in by_ta:assert by_ta[key]==text,'Changing I changed the QA text/page list'
    by_ta[key]=text
    records.append(dict(O=o,T=t,I=i,A=a,pages=qa['pages']))
  failure_selected=bridge.selected_for_qa([5,1,5],'c0n1o1q1',case,[]);failures=[]
  for t,i,a in itertools.product((0,1),repeat=3):
   try:bridge.build_qa(public,failure_selected,'synthetic summary',f'qa_t{t}i{i}a{a}',cfg)
   except ValueError as exc:failures.append(str(exc))
   else:raise AssertionError(('Expected the same O1 PDF/embedding mismatch failure',t,i,a))
  assert len(set(failures))==1 and 'PDF_page_count=3' in failures[0] and 'invalid_pages=[5, 5]' in failures[0]
 return dict(passed=True,external_API_calls=0,stub_PDF_page_count=3,stub_embedding_page_count=5,cap_before_validation_raw=raw,O0_pages_after_take9_valid_unique=[1,2],O1_repeated_pages_preserved=[1,1,1,2,2,2,3],successful_constructor_checks=len(records),same_failure_across_all_TIA_checks=len(failures),identical_failure=failures[0],same_pages_and_text_under_I=True,records=records)
def main():
 plan=json.loads((OUT/'plan.json').read_text());original_case=json.loads((OUT/'cohort.jsonl').read_text().splitlines()[0]);case=runner.generation_case(original_case);public=runner.public_input(case);cfg=plan['config'];arms=[a for a in plan['arms'] if a not in runner.ARMS];calls=[];traces={};old=bridge._complete
 def mocked(base_url,model,messages,max_tokens,stage,original_stream_field):
  context=bridge._CURRENT.get();arm=context['arm'];payload=dict(model=model,messages=copy.deepcopy(messages),max_tokens=max_tokens,temperature=.6 if stage=='retrieval' else .1,top_p=.95 if stage=='retrieval' else .001,chat_template_kwargs={'enable_thinking':False})
  if stage=='retrieval':payload.update(top_k=20,min_p=0)
  else:payload['repetition_penalty']=1.05
  provenance=runner.canonicalize_images(payload);bridge.validate_request(payload,stage,public,case,arm,cfg)
  calls.append(dict(arm=arm,stage=stage,image_count=len(provenance)))
  content='<document_summary>synthetic query summary</document_summary><selected_pages>'+','.join(map(str,case['candidate_pages_by_level']['0'][:3]))+'</selected_pages>' if stage=='retrieval' else '<scratchpad>synthetic model-free fixture</scratchpad><answer>synthetic</answer>'
  return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content),finish_reason='stop')])
 bridge._complete=mocked
 try:
  for arm in arms:
   value=bridge.run_arm(public,arm,cfg,OUT/'no_network_fixture','http://127.0.0.1:9/v1','docmemo-model',16384,case['sample_id'],1234,case);assert value['final_answer']=='synthetic';assert value['input']==public;assert len([e for e in value['trace'] if e['event']=='qa_input'])==1;traces[arm]=value
 finally:bridge._complete=old
 assert Counter(x['stage'] for x in calls)=={'retrieval':len(arms),'qa':len(arms)}
 # N0 formatter agrees with the ordinary-cube formatter for both C levels.
 for c in (0,1):
  arm=f'c{c}n0o0q1';path=bridge.summary_path(public,cfg);assert bridge.expected_retrieval(public,case,arm,cfg)==runner.expected_retrieval(public,case['candidate_pages_by_level'][str(c)],path,'prompts/page_retrieval_prompt.txt')
 # First-pass O replicates rank-before-cap and numeric presentation. No page
 # count sign convention is delegated to DocMemo's unsafe [:0] behavior.
 values=list(reversed(case['candidate_pages_by_level']['0'][:14]));assert bridge.selected_for_qa(values,'c0n0o0q1',case,[])==values[:9]
 actual=bridge.selected_for_qa(values,'c0n0o1q1',case,[]);assert len(actual)==9 and actual==sorted(actual)
 # T/I/A endpoints use exactly the same constructor as their Q aliases.
 selected=case['candidate_pages_by_level']['0'][:3];summary=bridge.memory(public,case,cfg)['doc_summary']
 for q in (0,1):
  cube=bridge.build_qa(public,selected,summary,f'c0n1o1q{q}',cfg);split=bridge.build_qa(public,selected,summary,f'qa_t{q}i{q}a{q}',cfg);assert cube['content']==split['content']
 malformed=malformed_selection_regression(public,cfg)
 result=dict(passed=True,bridge_arms=len(arms),mocked_logical_calls=len(calls),external_API_calls=0,GPU_used=False,case_id=case['sample_id'],ordinary_N0_retrieval_aliases_verified=2,QA_split_Q_endpoint_aliases_verified=2,all_arms_two_stage=True,canonical_PNG_pixel_validation_passed=True,malformed_selection_regression=malformed,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),bridge_sha256=hashlib.sha256((ROOT/'src/t029/bridge.py').read_bytes()).hexdigest(),calls=calls)
 (OUT/'bridge_no_network_preflight.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='calls'}))
if __name__=='__main__':main()
