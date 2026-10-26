"""Reproduce anonymous T041 outcome rows and explicit refusal diagnostics."""
from collections import Counter
import json
from pathlib import Path

from src.t041 import runtime,runner


def main():
    out=runtime.RUNTIME_DIR
    summary_path=out/'result_summary.json'
    summary=json.loads(summary_path.read_bytes())
    runner._need(summary.get('valid_effects_estimate_available')is True,'Complete validated fixed32 analysis required')
    logical_path=runtime.ARTIFACT_DIR/'reader/logical_results.jsonl'
    scores_path=runtime.ARTIFACT_DIR/'grading/formal_judgments.jsonl'
    logical={r['job_id']:r for r in runner._rows(logical_path)if r['split']=='formal'}
    scores={r['job_id']:r for r in runner._rows(scores_path)}
    runner._need(len(logical)==len(scores)==96 and set(logical)==set(scores),'All96 formal records required')
    fixed={r['sample_id']:r for r in summary['per_case']}
    counts={}
    for arm in ('A','B','C'):
        c=Counter()
        for jid,row in logical.items():
            if row['arm']!=arm:continue
            score=scores[jid]
            runner._need(score['score']==fixed[row['sample_id']]['scores'][arm] and
                row['pdf_sha256']==fixed[row['sample_id']]['pdf_sha256'],'Diagnostic identity/score differs')
            c['denominator']+=1
            if row['execution_status']=='success':
                c['normal']+=1
                label='explicit_not_answerable'if row['answer_type']=='not_answerable'else'answer_tag'
                c[label]+=1;c[label+'_correct']+=int(score['score'])
            else:c['known_format_or_execution_failure_zero']+=1
        counts[arm]=dict(c)
    runner._save_bytes_once(out/'formal_outcomes.jsonl',b''.join(runtime.encoded(r)+b'\n'for r in summary['per_case']))
    value=dict(experiment='T041',formal_denominator=32,by_arm=counts,
        definition='Explicit refusal means answer_type not_answerable; answer_tag is not a semantic claim that the free-text A response never refuses. Successful B/C answer programs return numeric values.',
        input_sha256={str(p):runtime.sha(p)for p in (summary_path,logical_path,scores_path)},
        source_sha256={str(Path(__file__).resolve()):runtime.sha(__file__)},
        reproduction_command=runtime.PYTHON+' -m src.t041.diagnostics',new_model_calls=0,new_judge_calls=0)
    runner._save_once(out/'reader_diagnostics.json',value)
    print(json.dumps(value,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
