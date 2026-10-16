"""No-network probe of the actual installed AG2 and legacy agent callbacks.

Only model requests/rendering are stubbed. Sentinel query feedback must visibly
fail to reach legacy retrieval before a different runner can claim to repair it.
"""
import contextlib, io, json, tempfile, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from importlib.metadata import version
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from autogen import GroupChat, GroupChatManager
import agent.retriever_agent as ret
import agent.reasoning_agent as rea
out=[]
for budget in [1,3,5,8]:
 events=[]
 with tempfile.TemporaryDirectory() as tmp:
  Path(tmp,'probe.pdf.json').write_text(json.dumps({'pages':{'1':{'summary':'probe'}}}))
  args=SimpleNamespace(summaries_dir=tmp, base_url_retrieval='http://unused',base_url_qa='http://unused',retrieval_model='stub',qa_model='stub',use_embedding_based_retrieval=False,retrieval_prompt_file='unused',qa_prompt_file='unused',max_tokens_retrieval=100,max_tokens_qa=100,max_pages=9,data_base_path=tmp,extract_text=False,image_dpi=150,max_call_retries=1)
  def retrieve(question,*a,**kw):
   events.append({'stage':'retrieve','query':question});return SimpleNamespace(content='<document_summary>stub</document_summary><selected_pages>1</selected_pages>')
  def read(*a,**kw):
   events.append({'stage':'read','pages':a[6]});return '<query_update>NEW QUERY</query_update><notes>missing a year</notes>'
  with patch.object(ret,'initialize_client',return_value=None),patch.object(rea,'initialize_client',return_value=None),patch.object(ret,'query_llm_for_page_retrieval',side_effect=retrieve),patch.object(rea,'query_llm_with_images',side_effect=read),patch.object(rea,'convert_pdf_pages_to_base64_images',return_value=([],[])),contextlib.redirect_stdout(io.StringIO()):
   r=ret.RetrieverAgent(args,llm_config=False,human_input_mode='NEVER');q=rea.ReasoningAgent(args,llm_config=False,human_input_mode='NEVER')
   chat=GroupChat(agents=[r,q],messages=[],max_round=budget)
   chat.select_speaker=lambda last,g:q if last==r else r
   manager=GroupChatManager(groupchat=chat,llm_config=False,human_input_mode='NEVER')
   manager.initiate_chat(message={'content':json.dumps({'doc_id':'probe.pdf','question':'ORIGINAL QUERY'})},recipient=r)
  out.append({'max_round':budget,'events':events,'retrievals':sum(e['stage']=='retrieve' for e in events),'reads':sum(e['stage']=='read' for e in events),'forwarded_new_query':any(e.get('query')=='NEW QUERY' for e in events)})
expected = {1:(1,0),3:(2,1),5:(3,2),8:(4,4)}
for row in out:
 assert (row['retrievals'],row['reads']) == expected[row['max_round']]
 assert not row['forwarded_new_query']
result = dict(ag2_version=version('ag2'), model_calls=0, results=out,
              scope='Real legacy callbacks and installed GroupChat; model/renderer stubs; not quality scores')
dest = ROOT/'research/results/T016/legacy_probe.json'
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
