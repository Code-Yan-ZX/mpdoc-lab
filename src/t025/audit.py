"""Independently audit fixed labels, per-case evidence, coverage and path counts.

No model/embedding/evaluator client is imported. This never assigns correctness.
Stage labels are trace-and-document annotations; their net is an accounting of
the existing paired scores rather than a component causal contribution.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'research/results/T025'
OLD = ROOT/'research/results/T021'
STAGES = ['execution','source_integrity','answerability','find','select','read','use','unknown']
METHODS = ['sd','sdp']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''): h.update(b)
    return h.hexdigest()


def rows(path):
    p = Path(path)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def strings(value):
    if isinstance(value, str): yield value
    elif isinstance(value, dict):
        for v in value.values(): yield from strings(v)
    elif isinstance(value, list):
        for v in value: yield from strings(v)


def pages(case, method, kind):
    result = case['results_by_method'][method]
    if kind == 'candidate':
        return set(result['candidates'][0]['candidates']) if result.get('candidates') else set()
    return {p for event in result.get('qa_inputs',[]) for p in event['image_physical_pages']}


def tally(records, field):
    buckets = defaultdict(list)
    for r in records: buckets[str(r[field])].append(r)
    return {k:{'local_wins':sum(r['direction']=='sdp_win' for r in v),
               'local_losses':sum(r['direction']=='sdp_loss' for r in v),
               'net_local':sum(1 if r['direction']=='sdp_win' else -1 for r in v),
               'n':len(v),'sample_ids':[r['sample_id'] for r in v]}
            for k,v in sorted(buckets.items())}


class Audit:
    def __init__(self): self.errors=[]; self.assertions=0

    def check(self, condition, message):
        self.assertions+=1
        if not condition: self.errors.append(message)

    def run(self, partial):
        manifest=json.loads((OUT/'input_manifest.json').read_text())
        self.check(sha(OUT/'cohort.jsonl')==manifest['cohort_sha256'],'cohort manifest hash')
        self.check(sha(OUT/'baseline_snapshot.json')==manifest['baseline_snapshot_sha256'],'old snapshot manifest hash')
        protected=json.loads((OUT/'baseline_snapshot.json').read_text())
        for spec in protected:
            self.check(sha(ROOT/spec['path'])==spec['sha256'],'protected source '+spec['path'])
        for path,expected in manifest['sources_and_inputs'].items():
            self.check(sha(path)==expected,'source/input manifest '+path)
        cases=rows(OUT/'cohort.jsonl'); by_id={c['sample_id']:c for c in cases}
        self.check(len(cases)==224 and len(by_id)==224,'all 224 unique fixed discordances')
        self.check([c['case_index'] for c in cases]==list(range(224)),'fixed case order')
        self.check([c['dataset_index'] for c in cases]==sorted(c['dataset_index'] for c in cases),'original dataset order')
        original=rows(OLD/'cohort.jsonl')
        old_scores={m:{r['sample_id']:r for r in rows(OLD/f'revision_v2/formal/{m}/scores.jsonl')} for m in METHODS}
        ids=[c['sample_id'] for c in original if old_scores['sd'][c['sample_id']]['score']!=old_scores['sdp'][c['sample_id']]['score']]
        self.check(ids==list(by_id),'selection equals every old score discordance')
        directions=Counter(c['direction'] for c in cases)
        self.check(directions=={'sdp_win':130,'sdp_loss':94},'fixed 130 wins and 94 losses')
        packet_index={r['sample_id']:r for r in rows(OUT/'packet_index.jsonl')}
        mechanical={r['sample_id']:r for r in rows(OUT/'mechanical_comparison.jsonl')}
        self.check(set(mechanical)==set(by_id),'all mechanical comparisons present')
        assignments=json.loads((OUT/'review_assignments.json').read_text())
        all_reviews=[]
        for name, assigned in assignments.items():
            reviewed=rows(OUT/f'reviews_{name}.jsonl')
            allowed={r['sample_id'] for r in assigned}
            self.check(all(r['sample_id'] in allowed for r in reviewed),'review shard identity '+name)
            all_reviews.extend(reviewed)
        self.check(len({r['sample_id'] for r in all_reviews})==len(all_reviews),'no duplicate per-case reviews')
        schema=json.loads((OUT/'review_schema.json').read_text())['required_fields']
        packet_bindings={}; labels=[]; visual_count=0; quoted=0
        for review in all_reviews:
            sid=review['sample_id']; case=by_id.get(sid)
            self.check(case is not None,'review belongs to cohort '+sid)
            if case is None: continue
            self.check(set(schema)<=set(review),'required review fields '+sid)
            if not set(schema)<=set(review): continue
            loser='sd' if case['direction']=='sdp_win' else 'sdp'; winner='sdp' if loser=='sd' else 'sd'
            self.check(review['review_index']==case['case_index'] and review['direction']==case['direction'] and review['losing_method']==loser,'review frozen direction/index '+sid)
            self.check(review['primary_stage'] in STAGES and review['review_status']=='completed','completed valid primary '+sid)
            self.check(review['primary_reason'] and review['subtype'] and review['first_behavior_difference'] and isinstance(review['necessary_fact_comparison'],dict),'reason and fact/behavior comparison '+sid)
            self.check(review['confidence'] in ['high','medium','low'] and isinstance(review['limitations'],list),'uncertainty recorded '+sid)
            pi=packet_index.get(sid)
            self.check(pi is not None,'packet index '+sid)
            if pi is None: continue
            actual=sha(pi['path']); packet_bindings[pi['path']]=actual
            self.check(actual==pi['sha256']==review['packet_sha256'],'packet hash '+sid)
            packet=json.loads(Path(pi['path']).read_text())
            self.check(packet['case']==case,'packet fixed case '+sid)
            failure=case['results_by_method'][loser]['execution_status']=='failed'
            self.check((review['primary_stage']=='execution')==failure,'execution zero has priority '+sid)
            is_na=case['input']['answer'].strip().lower()=='not answerable'
            self.check(review['primary_stage']!='answerability' or is_na,'NA classification scope '+sid)
            self.check(not(is_na and not failure) or review['primary_stage'] in ['answerability','unknown','source_integrity'],'NA not diagnosed via evidence-page absence '+sid)
            corpus={}
            for method in METHODS:
                side=packet['methods'][method]
                self.check(sha(side['trace_path'])==side['trace_sha256']==review['trace_sha256'][method],'original trace hash '+sid+'/'+method)
                self.check(old_scores[method][sid]==case['scores_by_method'][method],'original judge unchanged '+sid+'/'+method)
                corpus[method]={event:'\n'.join(str(e.get('raw_content','')) for e in side['trace']['trace'] if e.get('event')==event) for event in ['qa_raw','retrieval_raw']}
                corpus[method]['v2_terminal']='\n'.join(strings(side['result_v2']))
            observed=set()
            for obs in review['raw_observations']:
                method,event,quote=obs.get('method'),obs.get('event'),obs.get('quote')
                valid=method in corpus and event in corpus.get(method,{}) and isinstance(quote,str) and len(quote)>0 and quote in corpus[method][event]
                self.check(valid,'verbatim original observation '+sid+'/'+str(method)+'/'+str(event))
                if valid: observed.add(method);quoted+=1
            self.check(observed==set(METHODS),'both original sides quoted '+sid)
            evidence=review['original_evidence']; verified_pages=set()
            self.check(isinstance(evidence,list),'original evidence list '+sid)
            for ev in evidence:
                page=ev.get('physical_page'); valid=type(page) is int and 1<=page<=packet['pdf']['page_count']
                self.check(valid and bool(ev.get('fact')),'original PDF page/fact '+sid)
                if valid:verified_pages.add(page)
                self.check(ev.get('verified_by') in ['pdf_text','rendered_image'],'original verification method '+sid)
                if ev.get('verified_by')=='rendered_image':
                    q=Path(ev.get('image_path',''))
                    self.check(q.is_file(),'visual evidence exists '+sid)
                    if q.is_file():packet_bindings[str(q)]=sha(q);visual_count+=1
            stage=review['primary_stage']
            text_exposure={m:set() for m in METHODS}
            for exposure in review.get('qa_text_fact_exposure',[]):
                method=exposure.get('method'); page=exposure.get('physical_page'); quote=exposure.get('quote')
                actual_text='\n'.join(strings([a['actual_request_messages'] for a in packet['methods'].get(method,{}).get('attempts',[]) if a['stage']=='qa']))
                valid=method in METHODS and page in verified_pages and isinstance(quote,str) and quote and quote in actual_text
                self.check(valid,'actual QA text fact exposure '+sid+'/'+str(method))
                if valid:text_exposure[method].add(page)
            if stage in ['find','select','read','use']:
                self.check(bool(verified_pages),'fact-stage original PDF evidence '+sid)
                cq,qw=pages(case,loser,'candidate'),pages(case,winner,'qa')
                ql=pages(case,loser,'qa')
                qw=qw|text_exposure[winner]; ql=ql|text_exposure[loser]
                if stage=='find':self.check(bool((verified_pages&qw)-cq),'find fact absent loser candidates and read by winner '+sid)
                if stage=='select':self.check(bool((verified_pages&qw&cq)-ql),'select fact available but not read by loser '+sid)
                if stage in ['read','use']:self.check(bool(verified_pages&ql),'read/use original fact actually in loser QA '+sid)
            labels.append({**review,'is_NA':is_na,'loser_finish_reason':case['results_by_method'][loser].get('final_finish_reason'),
                'loser_extraction_reason':case['results_by_method'][loser]['final_extraction'].get('reason'),
                'same_candidate_set':mechanical[sid]['candidate_comparison']['same_set'] if sid in mechanical else None})
        pending=[sid for sid in by_id if sid not in {r['sample_id'] for r in all_reviews}]
        complete=not pending and len(all_reviews)==224
        if not partial:self.check(complete,'all224 reviews complete')
        summary={'task':'T025','analysis_kind':'fixed-score trace-path accounting, not component causal effects',
            'case_pairs':224,'reviewed_cases':len(all_reviews),'pending_cases':len(pending),
            'directions':dict(directions),'net_fixed_local_correct':36,'primary_stage':tally(labels,'primary_stage'),
            'by_NA':tally(labels,'is_NA'),'by_same_candidates':tally(labels,'same_candidate_set'),
            'by_failure_finish':tally([r for r in labels if r['primary_stage']=='execution'],'loser_finish_reason'),
            'by_failure_extraction':tally([r for r in labels if r['primary_stage']=='execution'],'loser_extraction_reason'),
            'by_confidence':tally(labels,'confidence'),'stage_by_direction':{s:tally([r for r in labels if r['primary_stage']==s],'direction') for s in STAGES},
            'new_generation_requests':0,'new_judge_requests':0,'gpu_calls':0}
        input_rows=[]; terminal_rows=[]
        for sid,comparison in mechanical.items():
            candidate_same=comparison['candidate_comparison']['same_set']
            presented_same=comparison['first_retrieval_comparison']['same_presented_order']
            group=('candidate_set_and_summary' if not candidate_same else
                   'same_candidates_summary_text' if presented_same else 'same_candidates_summary_availability')
            input_rows.append({'sample_id':sid,'direction':comparison['direction'],'input_branch':group})
            for method in METHODS:
                terminal=comparison['methods'][method]['terminal']
                if terminal['execution_status']=='failed':
                    reason=terminal['final_extraction']['reason']; finish=terminal['final_finish_reason']
                    kind='navigation_only' if reason=='navigation_only' else 'length' if finish=='length' else 'stop_format_rejection'
                    terminal_rows.append({'sample_id':sid,'direction':comparison['direction'],'terminal_failure_kind':kind})
        summary['earliest_input_branch_groups']=tally(input_rows,'input_branch')
        summary['execution_failure_groups_independent_of_review']=tally(terminal_rows,'terminal_failure_kind')
        summary['secondary_stage_occurrences_nonadditive']={stage:tally([r for r in labels if stage in r['secondary_stages']],'primary_stage') for stage in STAGES}
        if complete:
            self.check(sum(v['net_local'] for v in summary['primary_stage'].values())==36,'stage net exactly36')
        audit={'version':'T025_independent_review_audit_v1','created_utc':datetime.now(timezone.utc).isoformat(),
            'passed':not self.errors,'complete':complete,'assertions':self.assertions,'errors':self.errors,'pending_ids':pending,
            'counts':{'protected_files':len(protected),'case_pairs':224,'reviews':len(all_reviews),'original_quotes_checked':quoted,'visual_evidence_references':visual_count},
            'sources':{str(p):sha(p) for p in [Path(__file__),OUT/'cohort.jsonl',OUT/'review_schema.json',OUT/'review_assignments.json',OUT/'input_manifest.json',OUT/'packet_index.jsonl',OUT/'mechanical_comparison.jsonl'] if p.exists()},
            'review_sources':{str(p):sha(p) for p in OUT.glob('reviews_?.jsonl')},'packet_and_render_bindings':packet_bindings,
            'new_model_or_api_calls':0,'manual_correctness_labels_added':0}
        return audit,summary,sorted(all_reviews,key=lambda r:r['review_index'])


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--allow-partial',action='store_true');a=p.parse_args()
    audit,summary,merged=Audit().run(a.allow_partial)
    stem='partial_' if a.allow_partial else ''
    (OUT/(stem+'audit.json')).write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
    (OUT/(stem+'summary.json')).write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    if audit['passed'] and audit['complete']:
        (OUT/'reviewed224.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in merged))
    print(json.dumps({k:audit[k] for k in ['passed','complete','assertions','errors','counts']},ensure_ascii=False))
    raise SystemExit(0 if audit['passed'] else 1)


if __name__=='__main__':main()
