"""Assemble the completed factual review; read-only to generation and labels."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib
ROOT=Path('/home/yzx/doct/mpdoc-lab');OUT=ROOT/'research/results/T029_r2';ART=Path('/home/yzx/doct/artifacts/T029_r2');BASE=ART/'mechanism_packets'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text())
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
plan=load(OUT/'plan.json');sel=load(OUT/'mechanism_selection.json');audit=load(OUT/'mechanism_fact_audit.json');notes=load(ART/'mechanism_report_notes.json');reviews=[json.loads(z)for z in(OUT/'fact_reviews.jsonl').read_text().splitlines()]
ids=sel['selected_case_ids'];assert sel['final_selection']and len(ids)==12 and ids==[z['sample_id']for z in notes]==[z['sample_id']for z in reviews]and audit['passed'];primary=['s1c1p0','s0c0p0','docmemo_native']
quote_ids={'mmlb-1056':['E2','E7'],'mmlb-0579':['pdf_20_1'],'mmlb-0859':[],'mmlb-0903':['E3','E13','E14'],'mmlb-0120':[],'mmlb-0832':['E1'],'mmlb-0960':[],'mmlb-0704':['E3','E5'],'mmlb-1007':['pdf_28_1'],'mmlb-0270':[],'mmlb-0066':['E4','E7','E12'],'mmlb-0881':['E7','E10','E15','E16','E17']}
module_boundaries={
 'S':'Frozen SD versus local page-summary resource package. Content, format and length change together; it is not a pure summary-shortness treatment.',
 'C':'Frozen original SD online-retrieval candidates C0 versus historical local cached candidates C1; generation performs no fresh encoder calls.',
 'P':'Original SD uncapped selected-page QA versus first-nine cap; reader input is still the inherited SD QA implementation.',
 'N':'SD navigation versus DocMemo navigation context package: document structure, up-to-13 selection prompt and static doc_summary overriding generated query summary downstream. Individual pieces are not isolated by N.',
 'O':'O0 takes selected[:9], then follows SD real-PDF valid/unique handling. O1 keeps DocMemo prior rank, take-nine, numeric-sort and duplicate behavior. O may change subset when selection exceeds nine; it is not always mere order.',
 'Q':'Inherited SD QA input construction versus the DocMemo reader package (original-PDF text budget, image geometry and assessment prompt). No second model QA round is run.',
 'TIA':'Conditional C0N1O1 eight-cell decomposition of Q: T text source/budget, I original-150dpi versus DocMemo1800 geometry, A SD versus assessment prompt. Same already-determined pages/order at both I levels. Identical actual payloads share one physical request; they are not independent replications.'}
case_entries=[];lines=[
'# T029_r2：冻结首12例事实链回看','',
'这12例同时保留了收益、损失、无终答和证据不足的路径。可直接核到原页证据变化的例子是1056的具体债务行、0832的正式Unit1标题页、1007的具体兼容页（0832正确标题在SD生成摘要中已出现，因此并非新事实首次以文字进入）；另外多例的目标事实早已进入，差异发生在对象绑定、条件解释、页序或终答完成性。0903有评分差异尚不能由事实解释，1007的兼容句不证明排他性，0881的SD得分1伴随组件计数错误相消。它们都保留原分，不补写成方法成功。','',
'选例严格沿冻结plan顺序：可答题中，replica1的work `s1c1p0` 与SD `s0c0p0` 或 `docmemo_native` 至少一个原有0/1分歧，取首12。此前缺分不能跳过，未按收益大小、正负方向或新表现配平。该条件选择的12例不能估计1091题总体模块收益；总体效应由全量配对分析决定。','',
'这里work是冻结主端点S1C1P0；历史式有帽端点另为S1C1P1，二者不混称。阅读所选PDF页图像、Q0 QA模板及控制器继承SD，并非SDP新增阅读方法。S是摘要资源整包，N是DocMemo导航上下文整包，不能从单个处理水平继续声称其内部某一项已独立归因。','',
'表中分数顺序为work / SD / DocMemo。新gpt-6-luna判分、冻结T021同题同答案精确复用、执行失败记0分别留源。中断旧T029段及其928标签完全排除；没有新模型调用、人工改分或重评。','',
'| 序 | case | work / SD / DM | 事实链类型 |','|---:|---|:---:|---|']
for n,r in zip(notes,reviews):
 p=load(r['packet_path']);scores={a:p['arms'][a]['existing_judgment']['score']for a in primary};lines.append(f"| {len(case_entries)+1} | {n['sample_id']} | {' / '.join(str(scores[a])for a in primary)} | {n['classification']} |")
 evidence={e['id']:e for e in r['review'].get('evidence',[])};q=[]
 for eid in quote_ids[n['sample_id']]:
  e=evidence[eid];text=e.get('quote',e.get('exact_quote'));assert text
  q.append({'evidence_id':eid,'quote':text,'source_path':e.get('source_path',e.get('path')),'source_sha256':e['source_sha256'],'quote_sha256':hashlib.sha256(text.encode()).hexdigest(),'physical_page':e.get('page'),'arm':e.get('arm'),'packet_field':e.get('packetpath')})
 v=r['review'].get('visual_review',[]);v=v if isinstance(v,list)else[v];v=v+[*(r.get('independent_visual_supplement')or{}).get('visual_review',[])]
 prim={}
 for a in primary:
  z=p['arms'][a];qa=z['stages'].get('qa',{});pred=z['result']['predicted_answer'];assert pred in qa.get('raw_content','')
  prim[a]={'score':scores[a],'pages_for_qa':z['result']['pages_for_qa'],'execution_status':z['result']['execution_status'],'failure_kind':z['result'].get('failure_kind'),'predicted_answer':pred,'predicted_answer_sha256':hashlib.sha256(pred.encode()).hexdigest(),'raw_response_wire':qa.get('response_wire'),'judgment_source':z['existing_judgment']['judgment_source']}
 case_entries.append({**n,'primary_scores':scores,'PDF':p['PDF'],'packet_path':r['packet_path'],'packet_sha256':r['packet_sha256'],'review_path':r['review_path'],'review_sha256':r['review_sha256'],'primary_actual':prim,'report_quote_evidence':q,'visual_fact_evidence':v,'auxiliary_detail_view':r['review'].get('auxiliary_detail_view',[]),'cube_simple_edge_count':len(r['all_56_simple_edges'])})
lines+=['','每例完整29臂的导航、QA原文、输入页、物理wire与原分来源见 `fact_reviews.jsonl`；下面只列关键分叉。页码一律为PDF物理页，印刷页另注明。图形关系来自原页图实际查看及区域记录，不以抽取到图标题或GT页号交集替代。','']
for i,e in enumerate(case_entries,1):
 sid=e['sample_id'];s=e['primary_scores'];lines +=[f"## {i}. {sid}（{' / '.join(str(s[a])for a in primary)}）：{e['classification']}",'',e['conclusion']+' '+e['factor_paths']+' '+e['limitations'],'',f"实际QA页：work `{e['primary_actual']['s1c1p0']['pages_for_qa']}`；SD `{e['primary_actual']['s0c0p0']['pages_for_qa']}`；DM `{e['primary_actual']['docmemo_native']['pages_for_qa']}`。",'']
 for q in e['report_quote_evidence']:
  text=q['quote'];display=text if len(text)<=300 else text[:300]+' [截取，完整引文见JSON]'
  display=display.replace('\n',' ⏎ ')
  loc=f"PDF {q['physical_page']}"if q['physical_page']is not None else(q['arm']or'原证据')
  lines.append(f"- {loc} / {q['evidence_id']}：`{display}`。来源 `{q['source_path']}`，SHA-256 `{q['source_sha256']}`。")
 if e['visual_fact_evidence']:
  visual=e['visual_fact_evidence'][0];observation=visual.get('observation',visual.get('count_scope',visual.get('region_observations',visual.get('regions',''))));h=visual.get('source_sha256',visual.get('sha256'));pg=visual.get('physical_page',visual.get('page'))
  lines.append(f"- 原页图 {pg}：{observation} 图像 `{visual['path']}`，SHA-256 `{h}`。完整区域/计数范围见review；辅助高分辨裁剪若有，标明并非reader输入。")
 for a,label in zip(primary,['work','SD','DM']):
  z=e['primary_actual'][a]
  if z['predicted_answer']:
   text=z['predicted_answer'][:220].replace('\n',' ⏎ ');suffix=' [终答节选]'if len(z['predicted_answer'])>220 else''
   lines.append(f"- {label}终答{suffix}：`{text}`；实际response SHA-256 `{z['raw_response_wire']['sha256']}`，原分 `{z['score']}`。")
  else:lines.append(f"- {label}没有合法terminal，执行状态 `{z['execution_status']}`，原协议失败记0；完整raw/finish_reason保留于packet及review，不能拿scratchpad代终答。")
 lines +=['',f"PDF SHA-256 `{e['PDF']['sha256']}`；packet SHA-256 `{e['packet_sha256']}`；review SHA-256 `{e['review_sha256']}`。",'']
lines+=['## 证据与解释边界','',
'九页帽在0704、0066以及0903的特定固定背景下有0→1局部对照；这些例子反驳“绝对无效”，但不能据此宣布总体正收益。这些对照固定caption/目标页、改变其余上下文；被删页的具体内容、上下文数量与生成行为各自如何产生分差，未被继续独立拆分。','',
'0832的N1漏正式标题源并覆盖生成摘要，是清楚的损失链；N内含结构、13页提示和静态summary三项，现有N处理不能独立估算三项各自效应。O有纯顺序例（0120、0270等），也有超九页后改变子集的1007，不能统一写成“排序”。','',
'0903中C0N1O1Q0已完整写出正确四步骤却原分0，若干变体原分1；这里只能记录分差及原文，尚无证据把全部分差归为理解修复。1007只证明兼容而非only；0881得分正确与组件计数忠实也必须分开。0579、0704、0881的无terminal路径属于执行完成性，不能把逻辑别名数当独立模型失败次数。','',
'本回看不为任一模块命名创新，不从这12例给总体胜负比。全量因子估计需与这些实际机制相互约束；若模块在某题根本没有改变实际wire，就只能说该题未触发，不能推广为模块全局无用。','',
'## 可复算绑定','',
 f"plan SHA-256 `{audit['plan_sha256']}`；freeze SHA-256 `{audit['freeze_sha256']}`；selection SHA-256 `{audit['selection_sha256']}`。",'',
 f"锁定时judgments精确append前缀SHA-256 `{audit['frozen_selection_judgment_prefix_binding']['sha256']}`，{audit['frozen_selection_judgment_prefix_binding']['prefix_rows']}行 / {audit['frozen_selection_judgment_prefix_binding']['prefix_bytes']}字节。逐行rolling SHA重构命中；至第12例前{audit['frozen_selection_judgment_prefix_binding']['earlier_answerable_primary_complete_cases']}个可答题三主臂齐分；重算首12、方向和records完全相同，未重写selection。",'',
 f"独立事实审计passed：{audit['literal_quotes']}条literal引文、{audit['original_PDF_pages_reextracted']}个原PDF页重抽取、12×29={sum(audit['judgment_source_kind_counts'].values())}个固定分源与12×56={audit['simple_edges_total']}条因子相邻边绑定；原页图hash/实际QA来源及0881三张辅助clip按原顺序精确RGB重放。该审计核字节/页码/引用/原分来源；人工观察不是终答重评，也不冒称全1091页重渲染。",'',
 f"分源数量：`{json.dumps(audit['judgment_source_kind_counts'],ensure_ascii=False)}`。实际QA失败的0与normal terminal得0在完整review中分列。",'',
 f"完整reviews `{OUT/'fact_reviews.jsonl'}`，SHA-256 `{sha(OUT/'fact_reviews.jsonl')}`；事实审计 `{OUT/'mechanism_fact_audit.json'}`，SHA-256 `{sha(OUT/'mechanism_fact_audit.json')}`。",'',
 '全量模型生成、裁判和终审仍由根任务执行；本报告没有额外API调用，也没有改动冻结输入、旧基线或既有分数。','']
report=ROOT/'research/reports/T029_r2_mechanism_cases.md';report.write_text('\n'.join(lines))
index={'version':'T029_r2_first12_fact_review_v1','status':'complete','created_utc':datetime.now(timezone.utc).isoformat(),'plan_sha256':audit['plan_sha256'],'freeze_sha256':audit['freeze_sha256'],'mechanism_spec_sha256':audit['mechanism_spec_sha256'],'selection_sha256':audit['selection_sha256'],'selected_case_ids':ids,'selection_rule':'Frozen plan order, first12 answerable replica1 cases discordant on work-minus-SD or work-minus-DocMemo; no directional balancing or skipping missing prefix scores.','frozen_selection_judgment_prefix_binding':audit['frozen_selection_judgment_prefix_binding'],'module_boundaries':module_boundaries,'case_reviews':case_entries,'fact_reviews_path':str(OUT/'fact_reviews.jsonl'),'fact_reviews_sha256':sha(OUT/'fact_reviews.jsonl'),'fact_audit_path':str(OUT/'mechanism_fact_audit.json'),'fact_audit_sha256':sha(OUT/'mechanism_fact_audit.json'),'fact_audit_passed':audit['passed'],'report_path':str(report),'report_sha256':sha(report),'report_notes_path':str(ART/'mechanism_report_notes.json'),'report_notes_sha256':sha(ART/'mechanism_report_notes.json'),'builder_source_path':str(Path(__file__)),'builder_source_sha256':sha(__file__),'judgment_source_kind_counts':audit['judgment_source_kind_counts'],'unsupported_or_limited_claims':['0903: normal-terminal four-step control has score0; semantic scoring difference from several score1 variants is not established.','1007: compatibility sentence does not establish exclusivity required by only.','0881: SD score1 with wrong component counts cancelling to target difference; not evidence of faithful visual counting.','First12 chosen on primary discordance; no population module effect or independent-replication count from payload aliases.'],'new_API_calls':0,'new_judge_calls':0,'scores_modified':False,'frozen_sources_modified':False,'interrupted_T029_segment_used_for_selection_or_effects':False}
write(OUT/'mechanism_review.json',index)
print(json.dumps({'cases':len(case_entries),'index_sha256':sha(OUT/'mechanism_review.json'),'report_sha256':sha(report),'fact_audit_sha256':sha(OUT/'mechanism_fact_audit.json'),'fact_reviews_sha256':sha(OUT/'fact_reviews.jsonl')},ensure_ascii=False))
