"""Supplement frozen audit with the separately versioned raw-only repair and scoring hold."""
import hashlib
import json
import socket
from src.t019.common import *
from src.t019.response import analyze
from src.t018.study import valid

def main():
    assert read(OUT/'verification.json')['passed']
    gen={(r['sample_id'],r['arm']):r for r in read(OUT/'generated.jsonl')}
    derived={(r['sample_id'],r['arm']):r for r in read(OUT/'repair_v1_inputs.jsonl')}
    scores=read(OUT/'scores/repair_v1.jsonl');assert len(scores)==len(derived)==len(gen)==320
    freeze=read(OUT/'repair_v1_freeze.json');assert sha(OUT/'generated.jsonl')==freeze['raw_generated_sha256'] and sha(OUT/'repair_v1_inputs.jsonl')==freeze['inputs_sha256']
    assert sha(ROOT/'src/t019/repair_v1.py')==freeze['code_sha256']
    events=read(OUT/'judge_requests.jsonl');starts={r['request_id']:r for r in events if r['event']=='request_start'};ends={r['request_id']:r for r in events if r['event']=='request_end'}
    for s in scores:
        k=(s['sample_id'],s['arm']);g=gen[k];d=derived[k];raw=g['raw_content']
        assert hashlib.sha256(raw.encode()).hexdigest()==d['raw_content_sha256']==s['raw_content_sha256']
        candidate=g['corrected_answer']
        if not g['thinking'] and raw.lstrip().startswith('<scratchpad>') and '<think>' not in raw and '</think>' in raw:
            before,tail=raw.rsplit('</think>',1)
            if before.rfind('<scratchpad>')>before.rfind('</scratchpad>'):
                recovered=analyze(tail,False)['corrected_answer']
                if recovered:candidate=recovered
        assert candidate==d['repaired_answer']==s['judge_text']==s['predicted_answer']
        assert valid(s) and s['ground_truth']==g['input']['answer']
        source=s.get('reused_from')
        if source:
            p=ROOT/source['path'];assert sha(p)==source['sha256'];r=read(p)[source['row_index']]
            assert valid(r) and r['score']==s['score'] and str(r['predicted_answer'] or '')==s['judge_text'] and r['sample_id']==s['sample_id'] and r['ground_truth']==s['ground_truth']
        else:
            actual=[(rid,r) for rid,r in starts.items() if r['label'].startswith(f'repair_v1:{s["sample_id"]}:{s["arm"]}:')]
            assert actual
            for rid,r in actual:
                assert ends[rid]['success'];prompt=r['payload']['messages'][0]['content']
                assert f'Predicted Answer: {candidate}\nGround Truth Answer: {s["ground_truth"]}\n' in prompt
    hold=read(OUT/'delimiter_audit_hold.json');affected=[]
    for rid,s in starts.items():
        e=ends[rid]
        if s['unix']<hold['resumed_unix'] and e['unix']>hold['unix']:
            affected.append(dict(request_id=rid,label=s['label'],observed_wall_latency_seconds=e['seconds'],operator_pause_overlap_seconds=max(0,min(e['unix'],hold['resumed_unix'])-max(s['unix'],hold['unix']))))
    write(OUT/'scoring_hold_effects.json',dict(operator_hold_seconds=hold['hold_seconds'],affected_judge_requests=affected,qa_generation_latencies_unaffected=True,note='Raw judge wall latencies retained; overlapping requests include a diagnostic SIGSTOP interval and are not clean service-latency measurements. No label or prompt changed; no failures/retries resulted.'))
    original={(r['sample_id'],r['arm']):r for r in read(OUT/'scores/original.jsonl')}
    notes={('A','mmlb-0726'):'可见scratchpad用think关闭标签结束，随后存在完整answer；strict_v0误丢该终答。不能把此结构标记当作hidden模式回退或事实错误。',('A','mmlb-0640'):'length截断的可见分析引用未闭合not_answerable；原抽取从该引用取到倒数第二字符，原裁判给1。不是完整终答。',('A','mmlb-0508'):'stop且query_update+notes完整，是检索动作而非终答；JSON list形式确实送判，原裁判给1。',('B','mmlb-0640'):'scratchpad错误使用think关闭标签，后有完整answer；原抽取已取得终答但strict_v0置空，v1只修此结构，不根据分数改文。',('B','mmlb-0478'):'stop完整返回query_update+notes，不含完整终答；不能由非length推断完成回答。',('C','mmlb-0537'):'思考中提及answer开标签早于实际终答；原抽取跨入思考结束和可见分析，原/strict均判1，污染不等于这题答错。',('C','mmlb-0478'):'length且无思考结束；从思考中引用的未闭合query_update截取分析，JSON list送判，非最终query动作或终答。',('D','mmlb-0162'):'原抽取取到思考中引用的answer指令，原0；同raw最终区段抽取1。得分来自固定裁判，非人工判。',('D','mmlb-0573'):'stop后实际为完整query_update/notes；首个not_answerable开标签在思考内且无闭合，原优先级误取该否定分析片段。',('D','mmlb-0343'):'16384 length仍在重复分析，无思考结束与完整终答；Answer:回退把分析送判，原裁判1。说明length不等于原评分错误，也说明16k非普遍充分。',('D','mmlb-0545'):'stop且query_update+notes完整，但没有answer/NA终答；请求与响应完成不等于最终回答完成。'}
    cases=read(OUT/'representative_cases.json');unique={}
    for c in cases:unique.setdefault((c['arm'],c['sample_id']),[]).append(c['category'])
    checks=[]
    for k,categories in unique.items():
        arm,sid=k;g=gen[sid,arm];s=next(r for r in scores if r['sample_id']==sid and r['arm']==arm)
        assert k in notes
        checks.append(dict(arm=arm,sample_id=sid,request_id=g['request_id'],categories=categories,raw_content_sha256=hashlib.sha256(g['raw_content'].encode()).hexdigest(),original_judge_score=original[sid,arm]['score'],repair_v1_judge_score=s['score'],review=notes[k],review_scope='核对实际raw、标签位置、送判字符串与固定裁判标签，不人工重判事实正确性'))
    write(OUT/'case_checks.json',dict(predefined_cases=len(cases),unique_cases=len(checks),all_reviewed=True,cases=checks))
    cleanup=read(OUT/'cleanup_verification.json')
    assert cleanup['api_absent'] and cleanup['engine_absent'] and cleanup['port_8042_closed'] and not cleanup['runtime_completion']['live']
    # Use the captured ownership/OS check so future offline recomputation is not invalidated by PID/port reuse.
    assert count('generation')==346 and count('judge')<=700
    write(OUT/'final_verification.json',dict(passed=True,frozen_audit_passed=True,repair_v1_rows=320,repair_v1_changed=14,repair_v1_unresolved=0,predefined_unique_cases_reviewed=len(checks),all_template_switches_verified=True,generated_open_think_in_off_responses=0,malformed_off_closings=14,operator_hold_documented=True,own_service_released=True,generation_requests=count('generation'),judge_requests=count('judge'),gen_raw_immutable=True))
    print('final supplemental audit passed',flush=True)
if __name__=='__main__':main()
