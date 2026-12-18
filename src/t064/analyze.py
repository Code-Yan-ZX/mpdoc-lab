"""Offline full-denominator analysis. Reads public inputs and saved labels only."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
import random
import time

from .common import ART, OUT, PLAN, ROOT, digest, load_plan, rows, save, sha
from . import judge
from src.t063.analyze import (totals, read_spec, request_ledger, generation_cost,
                              case_mechanism, mechanism_totals, unique, quantile)

ARMS = ('base', 'insight')
BOOTSTRAP_DRAWS = 20000
BOOTSTRAP_SEED = 20261119064


def bound_stats(ids, public, generated, labels, allow_point):
    """All planned identities remain in each denominator, even before dispatch."""
    ids = list(ids)
    n = len(ids)
    arms = {}
    for arm in ARMS:
        observed = [labels.get((sid, arm)) for sid in ids]
        settled = [l for l in observed if l and l.get('unresolved_judge') is False
                   and type(l.get('score')) is int and l['score'] in (0, 1)]
        correct = sum(l['score'] for l in settled)
        missing = n-len(settled)
        arms[arm] = dict(planned_cases=n, generated=sum((sid, arm) in generated for sid in ids),
            settled=len(settled), unresolved=missing, known_correct_subtotal=correct,
            correct=correct if allow_point and not missing else None,
            accuracy=correct/n if allow_point and n and not missing else None,
            accuracy_bounds=[correct/n, (correct+missing)/n] if n else None,
            known_execution_failures=sum(generated.get((sid, arm), {}).get('outcome_known') is True
                and generated.get((sid, arm), {}).get('execution_status') == 'failed' for sid in ids),
            unknown_generations=sum(generated.get((sid, arm), {}).get('outcome_known') is False for sid in ids),
            missing_generation_ids=[sid for sid in ids if (sid, arm) not in generated],
            unresolved_judgment_ids=[sid for sid in ids if (sid, arm) in generated
                and ((sid, arm) not in labels or labels[sid, arm].get('unresolved_judge') is not False)])
    known, lower, upper = [], 0, 0
    for sid in ids:
        a, b = [labels.get((sid, arm), {}) for arm in ARMS]
        sa = a.get('score') if a.get('unresolved_judge') is False else None
        sb = b.get('score') if b.get('unresolved_judge') is False else None
        if type(sa) is int and type(sb) is int:
            known.append(sb-sa)
        lower += (sb if type(sb) is int else 0)-(sa if type(sa) is int else 1)
        upper += (sb if type(sb) is int else 1)-(sa if type(sa) is int else 0)
    paired = dict(expected_pairs=n, settled_pairs=len(known), unsettled_pairs=n-len(known),
        wins=sum(d > 0 for d in known) if allow_point and len(known) == n else None,
        losses=sum(d < 0 for d in known) if allow_point and len(known) == n else None,
        ties=sum(d == 0 for d in known) if allow_point and len(known) == n else None,
        net_correct=sum(known) if allow_point and len(known) == n else None,
        delta_pp=100*sum(known)/n if allow_point and n and len(known) == n else None,
        delta_bounds_pp=[100*lower/n, 100*upper/n] if n else None,
        known_pair_subtotal=dict(wins=sum(d > 0 for d in known), losses=sum(d < 0 for d in known),
            ties=sum(d == 0 for d in known)), pdf_paired_bootstrap_95ci_pp=None)
    return dict(planned_cases=n, arms=arms, insight_minus_base=paired)


def bootstrap(ids, public, labels):
    groups = defaultdict(lambda: [0, 0])
    for sid in ids:
        group = groups[public[sid]['pdf_sha256']]
        group[0] += labels[sid, 'insight']['score']-labels[sid, 'base']['score']
        group[1] += 1
    clusters = list(groups.values())
    rng = random.Random(BOOTSTRAP_SEED)
    draws = []
    for _ in range(BOOTSTRAP_DRAWS):
        chosen = [rng.choice(clusters) for _ in clusters]
        draws.append(100*sum(x[0] for x in chosen)/sum(x[1] for x in chosen))
    return dict(pdf_paired_bootstrap_95ci_pp=[quantile(draws, .025), quantile(draws, .975)],
        bootstrap=dict(unit='physical PDF SHA256', clusters=len(clusters), draws=BOOTSTRAP_DRAWS,
            seed=BOOTSTRAP_SEED, method='paired cluster percentile; question-weighted ratio after cluster resampling'))


def analyze(plan_path=PLAN, *, out=OUT, art=ART, report_path=None):
    """No private file, model client or GPU is opened by this function."""
    out, art = Path(out), Path(art)
    plan, ph = load_plan(plan_path, private=False)
    if plan.get('questions') != 1091 or plan.get('arms') != list(ARMS):
        raise ValueError('Expected the full1091 two-checkpoint cohort')
    judge.standing.evaluator_functions()
    public = unique(rows(plan['public_cases_path']), lambda r: r['sample_id'], 'public case')
    if len(public) != 1091 or any(c['split'] != 'formal' for c in public.values()):
        raise ValueError('Every original identity including interface must remain formal')
    inventory = json.loads((out/'evaluation_inventory.json').read_text())
    groups = inventory['groups']
    truth_identity = plan['private_manifest'].get(str(Path(plan['truth_path']).resolve()))
    if (inventory.get('experiment') != 'T064' or inventory['plan_sha256'] != ph
            or inventory['public_cases_sha256'] != sha(plan['public_cases_path'])
            or truth_identity is None or inventory.get('private_truth_sha256') != truth_identity
            or set(groups) != set(public) or any(g not in ('single', 'multi', 'NA', 'unannotated') for g in groups.values())):
        raise ValueError('Judge-exported stratum inventory differs from complete public cohort')
    generated = unique(rows(out/'results.jsonl'), lambda r: (r['sample_id'], r['arm']), 'generation')
    labels = unique(rows(out/'judgments.jsonl'), lambda r: (r['sample_id'], r['arm']), 'judgment')
    expected = {(sid, arm) for sid in public for arm in ARMS}
    for result in generated.values():
        judge.validate_result(result, public, ph)
        envelope = read_spec(result['author_artifact'])
        identity = {k: result[k] for k in ('plan_sha256', 'sample_id', 'arm', 'case_sha256')}
        if (envelope.get('identity') != identity
                or envelope.get('result') != {k:v for k,v in result.items() if k != 'author_artifact'}):
            raise ValueError('Result differs from authoritative terminal artifact')
    jj = judge.Journal(ph, plan, out=out, art=art)
    for key, label in labels.items():
        if key not in generated:
            raise ValueError('Label has no terminal generation')
        result = generated[key]
        expected_label = {k:result[k] for k in ('sample_id', 'arm', 'split', 'doc_id', 'pdf_sha256',
                                                'case_sha256', 'predicted_answer')}
        expected_label.update(plan_sha256=ph, generation_sha256=digest(result),
                              contract=judge.standing.CONTRACT, evaluation_group=groups[key[0]])
        if any(label.get(k) != v for k,v in expected_label.items()):
            raise ValueError('Judgment identity, stratum or evaluator contract differs')
        if label.get('unresolved_judge') is True:
            if label.get('score') is not None:
                raise ValueError('Unknown judgment must retain null')
        elif label.get('unresolved_judge') is not False or result['outcome_known'] is not True:
            raise ValueError('Unsettled execution has a settled label')
        elif result['execution_status'] == 'failed':
            if type(label.get('score')) is not int or label['score'] != 0 or label.get('execution_failure') is not True or label.get('judgment_source') != 'known_execution_failure_zero':
                raise ValueError('Known execution failure overlay differs')
        elif not judge.cacheable(label):
            raise ValueError('Successful generation lacks a valid standing label')
        judge.verify_provenance(label, jj)
    starts, ends = request_ledger(rows(out/'generation_events.jsonl'), ph, native=True)
    contract_failures = []
    for rid, start in starts.items():
        case = public.get(start['sample_id'])
        if case is None or start['arm'] not in ARMS or start['case_sha256'] != digest(case):
            raise ValueError('Native request/public case identity differs')
        for event in (start, ends.get(rid)):
            if event is not None:
                atomic = art/'event_records'/f'{rid:06d}.{event["event"]}.json'
                if json.loads(atomic.read_text()) != event:
                    raise ValueError('JSONL event differs from authoritative atomic side record')
        end = ends.get(rid, {})
        if end.get('outcome') == 'received':
            request, raw = read_spec(start['request']), read_spec(end['response'])
            identity = {k:start[k] for k in ('plan_sha256', 'sample_id', 'arm', 'case_sha256', 'request_id', 'payload_sha256')}
            matches = raw['prompt_token_ids'] == request['source_prompt_ids']
            if raw.get('identity') != identity or raw.get('usage') != end['usage'] or end.get('backend_expanded_prompt_matches_source') is not matches:
                raise ValueError('Received native envelope/usage identity differs')
            if not matches or raw.get('finished') is not True:
                contract_failures.append(rid)
    for key, result in generated.items():
        actual = [rid for rid, s in starts.items() if (s['sample_id'], s['arm']) == key]
        if result['physical_request_ids'] != actual:
            raise ValueError('Terminal generation omitted or cited foreign physical work')
        if result['outcome_known'] and any(ends.get(rid, {}).get('outcome') != 'received' for rid in actual):
            raise ValueError('Known terminal generation cites unknown physical work')
    gate_path = out/'interface_gate.json'
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else None
    if gate and (gate.get('plan_sha256') != ph or type(gate.get('passed')) is not bool):
        raise ValueError('Interface gate identity differs')
    gate_passed = gate.get('passed') if gate else None
    settled = set(generated) == expected and set(labels) == expected and all(l.get('unresolved_judge') is False for l in labels.values())
    point_allowed = settled and gate_passed is True and not contract_failures
    all_ids = list(public)
    formal = bound_stats(all_ids, public, generated, labels, point_allowed)
    formal.update(entered=gate_passed is True,
                  evaluation_status='COMPLETE' if point_allowed else 'NOT_EVALUATED' if gate_passed is not True else 'INCOMPLETE')
    if point_allowed:
        formal['insight_minus_base'].update(bootstrap(all_ids, public, labels))
    mechanisms = {key:case_mechanism({**r, 'author_artifact':None}, public[key[0]]) for key,r in generated.items()}
    for arm in ARMS:
        part = {rid:s for rid,s in starts.items() if s['arm'] == arm}
        formal['arms'][arm]['generation_cost'] = generation_cost(part, ends)
        formal['arms'][arm]['mechanism'] = mechanism_totals([v for k,v in mechanisms.items() if k[1] == arm])
    strata = {g:bound_stats([sid for sid in public if groups[sid] == g], public, generated, labels, point_allowed)
              for g in ('single', 'multi', 'NA', 'unannotated')}
    exposed = [sid for sid,c in public.items() if c.get('t063_exposure') is not None]
    remainder = [sid for sid in public if sid not in set(exposed)]
    corrected = [sid for sid,c in public.items() if c.get('source_correction')]
    diagnostics = dict(t063_exposed=bound_stats(exposed, public, generated, labels, point_allowed),
        historical_remainder=bound_stats(remainder, public, generated, labels, point_allowed),
        source_corrected=bound_stats(corrected, public, generated, labels, point_allowed),
        exposure_note='14 T063-exposed and1077 remainder are historical development diagnostics, not an independent new test.')
    phases = rows(out/'owner_receipts.jsonl')
    if any(p.get('plan_sha256') != ph for p in phases):
        raise ValueError('Foreign GPU owner receipt')
    active_path = out/'active_owner.json'
    active = json.loads(active_path.read_text()) if active_path.exists() else None
    released = all(p.get('released') is True for p in phases) and (active is None or active.get('state') == 'released')
    cost = generation_cost(starts, ends)
    judge_pending = sorted(set(jj.starts)-set(jj.ends))
    judge_bad = [rid for rid,end in jj.ends.items() if end.get('outcome') != 'received']
    outstanding = bool(cost['pending_request_ids'] or cost['unknown_or_failed_request_ids'] or judge_pending or judge_bad)
    complete = point_allowed and not outstanding and released
    status = 'COMPLETE' if complete else 'STOPPED_AT_INTERFACE' if gate_passed is False else 'INCOMPLETE'
    workflow = json.loads((out/'workflow_started.json').read_text()) if (out/'workflow_started.json').exists() else {}
    finished = json.loads((out/'workflow_complete.json').read_text()) if (out/'workflow_complete.json').exists() else {}
    wall = finished['unix']-workflow['unix'] if 'unix' in finished and 'unix' in workflow else None
    snapshot_unix = time.time()
    summary = dict(experiment='T064', plan_sha256=ph, analyzed_unix=snapshot_unix, status=status,
        complete=complete, formal_effects_reported=point_allowed, executed_outputs_settled=settled,
        expected_results=2182, generated_results=len(generated), judgments=len(labels), questions=1091,
        physical_pdfs=len({c['pdf_sha256'] for c in public.values()}), formal=formal, strata=strata,
        diagnostics=diagnostics, smoke_gate=gate, native_contract_failure_ids=contract_failures,
        physical_generation=cost, judge_cost=dict(physical_requests=len(jj.starts), pending_request_ids=judge_pending,
            unknown_or_failed_request_ids=judge_bad,
            prompt_tokens=totals([(jj.ends.get(rid, {}).get('usage') or {}).get('prompt_tokens') for rid in jj.starts]),
            completion_tokens=totals([(jj.ends.get(rid, {}).get('usage') or {}).get('completion_tokens') for rid in jj.starts])),
        runtime=dict(all_recorded_owners_released=released, owner_receipts=phases,
            owned_phase_wall_seconds=totals([p.get('seconds') for p in phases]), workflow_wall_seconds=wall,
            workflow_observed_elapsed_seconds=snapshot_unix-workflow['unix'] if 'unix' in workflow else None,
            wall_note='Before workflow_complete exists, elapsed is an observation, never labelled final wall time.'),
        case_attempts=dict(records=len(rows(out/'case_attempts.jsonl'))), source_correction=plan.get('source_correction', {}),
        historical_exposure=True, independent_confirmation=False, innovation_evaluated=False,
        estimand='Released InSight-doc checkpoint minus Qwen3VL8B under the same author zoom core; no new exploration mechanism or zoom ablation.')
    decision = dict(experiment='T064', plan_sha256=ph, status=status, complete=complete,
        formal_effects_reported=point_allowed, innovation_evaluated=False,
        independent_confirmation=False, all_recorded_owners_released=released,
        automatic_expansion_authorized=False,
        interpretation='A full historical checkpoint comparison; neither originality nor external SOTA follows from its score.')
    out.mkdir(parents=True, exist_ok=True)
    save(out/'summary.json', summary); save(out/'decision.json', decision)
    pairs = []
    for sid,c in public.items():
        row = dict(sample_id=sid, doc_id=c['doc_id'], pdf_sha256=c['pdf_sha256'],
                   t063_exposure=c.get('t063_exposure'), source_corrected=bool(c.get('source_correction')), group=groups[sid])
        for arm in ARMS:
            r,l = generated.get((sid,arm)),labels.get((sid,arm))
            row.update({arm+'_score':l.get('score') if l else None,
                        arm+'_execution_status':r['execution_status'] if r else 'missing',
                        arm+'_prediction':r['predicted_answer'] if r else None})
        pairs.append(row)
    with (out/'paired.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(pairs[0])); writer.writeheader(); writer.writerows(pairs)
    target = Path(report_path) if report_path else ROOT/'research/reports/T064_report.md'
    target.parent.mkdir(parents=True, exist_ok=True)
    arm_text = []
    for arm in ARMS:
        s = formal['arms'][arm]
        arm_text.append(f"{arm}: {s['correct']}/1091 ({100*s['accuracy']:.3f}%)" if point_allowed
            else f"{arm}: 已知正确{s['known_correct_subtotal']}，已结清{s['settled']}/1091，完整分母界限{s['accuracy_bounds']}；准确率未报告")
    p = formal['insight_minus_base']
    comparison = (f"成对{p['wins']}胜、{p['losses']}负、{p['ties']}平；差值{p['delta_pp']:+.3f}pp，PDF SHA聚类95%区间{p['pdf_paired_bootstrap_95ci_pp']}pp。"
                  if point_allowed else f"未结清或未进入正式；仅报告完整1091分母差值界限{p['delta_bounds_pp']}pp，不以已完成子集冒充全量。")
    target.write_text(f"""# T064：官方 InSight-doc 全量受控复现

## SUMMARY

状态 **{status}**；{len(generated)}/2182个终态结果，{len(labels)}/2182个标签，完整计划每组1091题、{summary['physical_pdfs']}个物理PDF。

## RESULTS

{'；'.join(arm_text)}。{comparison}

已知执行失败（按冻结终答覆盖计0）：base {formal['arms']['base']['known_execution_failures']}、insight {formal['arms']['insight']['known_execution_failures']}；unknown仍为null。技术接口题包括在1091中，不额外重跑。分组与14题T063暴露/1077题历史remainder诊断见summary.json，均非新独立测试。

## DEVIATIONS

源纠正：{json.dumps(plan.get('source_correction', {}), ensure_ascii=False)}。正确mi_phone仅用于T064，两组相同；旧T053/T063结果未改。与历史9B管线还存在模型、Agent、输入和来源差异，不能作单一因果比较。

本轮native引擎图片上限512、GPU memory utilization .80；作者256K/Ray/原依赖和原论文评价器与本地128K/native vLLM/standing评价存在偏离。预检最长初始输入122987 token，131072上下文剩余8085 token，原作者clamp会相应限制响应；CPU完整页编码通过不表示468页已在GPU完成，实际执行状态以终态和native记录为准。

## ANOMALIES

原生合同失败request IDs：{contract_failures}。没有终态的计划身份仍计入1091完整分母；裁判或生成unknown保持null。

Native物理调用{len(starts)}次，received {cost['received']}；输入token {cost['prompt_tokens']}，输出token {cost['completion_tokens']}。裁判物理调用{len(jj.starts)}次，未决{len(judge_pending)}，失败/未知{len(judge_bad)}。owner累计秒{summary['runtime']['owned_phase_wall_seconds']}；最终workflow wall秒{wall}，当前观察elapsed秒{summary['runtime']['workflow_observed_elapsed_seconds']}。生成请求时间、含模型加载的owner时间与wall分别记账；workflow_complete尚未存在时，wall为null，elapsed只是本次离线分析快照；未知usage不作0。

## OWN ANALYSIS

这比较作者checkpoint与原8B在同一作者核心中的表现；没有加入或验证我们的互补探索、对称破缺或等变创新，没有zoom消融。数据全部历史曝光，训练重合未知，不主张独立泛化或外部SOTA。

## QUESTIONS

公开checkpoint的训练重合与新机制收益均未由此实验识别；本轮不自动扩展实验。

全部计数、分层、界限、配对CSV、原生/裁判wire与owner来源见[summary]({out/'summary.json'})。冻结计划SHA `{ph}`。本报告由无模型/API/GPU调用的离线analyze生成。
""")
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', default=str(PLAN)); parser.add_argument('--out', default=str(OUT))
    parser.add_argument('--art', default=str(ART)); args = parser.parse_args()
    result = analyze(args.plan, out=args.out, art=args.art)
    print(json.dumps({k:result[k] for k in ('status', 'complete', 'formal_effects_reported', 'expected_results')}))
