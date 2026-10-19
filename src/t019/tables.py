"""Render final observed metrics; no calls, no selection or model changes."""
from src.t019.common import *

def pct(n,d=80):return f'{n}/{d} ({100*n/d:.2f}%)'
def table(header,rows):return '\n'.join(['| '+' | '.join(header)+' |','|'+'|'.join(['---']*len(header))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def main():
    m=read(OUT/'metrics.json');arms=m['arms'];audit=read(OUT/'scoring_behavior_audit.json');cost=m['budget']
    pieces=['# T019 完整结果表','本benchmark内部开发诊断，固定80题/58文档；原抽取是主结果，严格终答抽取来自同raw，新增生成0。非独立泛化验证。所有分母保留。']
    rows=[]
    for a,v in arms.items():
        s=v['scores']['original'];rows.append([a,v['thinking'],v['budget'],pct(s['overall']['correct']),pct(s['answerable']['correct'],60),pct(s['notanswerable']['correct'],20)])
    pieces+=['## 原抽取成绩',table(['组','thinking','max_tokens','总计','可答','不可答'],rows)]
    rows=[]
    for a,v in arms.items():rows.append([a,pct(v['finish_reasons'].get('length',0)),pct(v['final_complete']),pct(v['response_complete']),pct(v['empty_answer']),pct(v['thinking_unfinished']),pct(v['no_final_answer'])])
    pieces+=['## 完成与截断',table(['组','length','完整终答','完整响应含query','空送判','未见思考结束','无完整终答'],rows),'完整终答=最终区段中scratchpad之外有非空闭合answer/NA标签；完整响应另允许完整query_update+notes。均不是正确性定义，finish_reason独立记录。']
    rows=[]
    for a,v in arms.items():rows.append([a,pct(v['extraction_from_thinking']),pct(v['extraction_from_scratchpad']),pct(v['extraction_unclosed_tag']),pct(v['extraction_has_analysis_markup']),pct(v['length_complete']),pct(v['nonlength_incomplete'])])
    pieces+=['## 原抽取结构诊断',table(['组','起点在模型思考','起点在scratchpad','未闭合标签截段','送判含分析标记','length且终答完整','非length但终答不完整'],rows),'标签起点诊断不等于这些题都答错；判分与完整性是两列。代表病例按预设SHA规则选取并单独核查。']
    rows=[]
    for a,v in arms.items():
        c=v['cost'];rows.append([a,c['completion_tokens'],f"{c['completion_tokens_mean']:.1f}",f"{c['latency_seconds_mean']:.2f}",f"{c['latency_seconds_p50']:.2f}",f"{c['latency_seconds_p95']:.2f}",c['prompt_tokens']])
    pieces+=['## 生成实耗',table(['组','输出tokens合计','均值','延迟均值s','p50s','p95s','输入tokens合计'],rows),'每组80次新生成，传输重试另见cost_details.json。并发请求延迟相加不能当GPU墙时；各组共享同一服务和前缀缓存。货币单价/账单不可核实，金额未知。']
    rows=[]
    for pair in ['D-C','D-B']:
        s=m['paired']['original'][pair];ci=s['ci95_document_paired_percentile'];rows.append([pair,f"{s['difference_pp']:+.2f}",f'[{ci[0]:.2f}, {ci[1]:.2f}]',s.get('win',0),s.get('loss',0),s.get('both_correct',0),s.get('both_wrong',0)])
    pieces+=['## 两个预设主比较（原抽取）',table(['比较','Δpp','文档聚类95%CI','胜','负','同对','同错'],rows),'文档整簇配对bootstrap100000次，numpy default_rng seed20261019；两比较共享重采样。其他比较仅诊断，详见metrics.json及paired/逐题文件。区间跨0不等于等效。']
    rows=[]
    for a,v in arms.items():
        s=v['scores']['corrected'];extra=audit['current']['corrected'][a];rows.append([a,pct(s['overall']['correct']),pct(s['answerable']['correct'],60),pct(s['notanswerable']['correct'],20),extra.get('NA_empty',0)+extra.get('answerable_empty',0),extra.get('NA_empty_scored_correct',0),s['reused']])
    pieces+=['## 同raw strict_v0严格终答抽取（预设后处理诊断）',table(['组','总计','可答','不可答','空送判','空NA获分','精确复用判分'],rows),'strict_v0只取思考结束后、scratchpad之外的最后完整终答标签；否则空。注意：false组14条scratchpad错误用think关闭，strict_v0会误丢其真实终答；下面不是已验证的抽取修复。不把该列变化与thinking/预算主效应合并。新增生成0；所有新裁判与精确复用来源均留存。原提示下空NA可能获分，依题而异；此类信用不代表答案完成或事实质量提高。']
    rows=[]
    for pair in ['D-C','D-B']:
        s=m['paired']['corrected'][pair];ci=s['ci95_document_paired_percentile'];rows.append([pair,f"{s['difference_pp']:+.2f}",f'[{ci[0]:.2f}, {ci[1]:.2f}]',s.get('win',0),s.get('loss',0)])
    pieces+=[table(['后处理诊断比较','Δpp','文档聚类95%CI','胜','负'],rows)]
    repair=read(OUT/'repair_v1_summary.json')
    repair_rows=[]
    for a,v in repair['arms'].items():repair_rows.append([a,v['changed'],pct(v['correct']),pct(v['answerable_correct'],60),pct(v['na_correct'],20),v['empty'],v['empty_na_credit']])
    pieces+=['## 同raw repair_v1最小结束标签修正（post hoc）',table(['组','恢复文本数','总计','可答','不可答','空送判','空NA获分'],repair_rows),'仅把false组未关闭scratchpad中的think关闭标签当作可见分析结束，恢复其后的闭合终答；其他文本与strict_v0相同。14条变化，319条精确复用，仅新增1裁判、0生成。修正后A/B可识别终答为61/66，而非冻结严格协议的56/57；两种口径分列，不回写主完整率。仍需验证其余格式歧义和空NA规则。配对统计另见repair_v1_metrics.json，均为后处理诊断。']
    pieces+=['## 总账',f"生成 {cost['generation']['requests']}/400；裁判 {cost['judge']['requests']}/700；单卡服务 {cost['own_gpu_service_seconds']/60:.2f}/240分钟。服务已停止={not cost['gpu_live']}。货币金额未知。实际HTTP请求、响应全部字段、usage、耗时、实际送判字符串及复用来源见results/T019/；含base64的精确wire、PNG和token数组在ARTIFACT_ROOT/T019，artifact_manifest.jsonl记录路径/hash。",'复算：`python -m src.t019.analyze`、`python -m src.t019.scoring_audit`、`python -m src.t019.cost_details`、`python -m src.t019.tables`。Python环境见src/t019/README.md；验证用`python -m src.t019.verify`及`python -m src.t019.final_audit`。']
    (ROOT/'research/reports/T019_tables.md').write_text('\n\n'.join(pieces)+'\n')
if __name__=='__main__':main()
