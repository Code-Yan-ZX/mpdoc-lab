"""Exercise the actual CLI adapter with synthetic model/render callbacks.

Uses local dataset metadata/summaries; no network, GPU, or real model inference.
"""
import contextlib
import io
import json
from pathlib import Path
import re
import sys
import tempfile
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.t016.run_cycles import main


def run():
    samples=json.loads((ROOT/'data/MMLongBench/samples.json').read_text())
    entries=json.loads((ROOT/'data/MMLongBench/query_top_pages/top_pages_k30_full.json').read_text())['entries']
    cache={(r['doc_id'],r['question']):r['top_pages'] for r in entries.values()}
    index=next(i for i,s in enumerate(samples) if len(cache.get((s['doc_id'],s['question']),[]))>=25)
    outputs=[]
    for budget,page_budget,expected in [(1,19,1),(3,19,3),(5,19,5),(8,19,8),(8,9,3)]:
        prompts=[]
        def call(client,model,content,stage,max_tokens,pages=None,hashes=None):
            prompts.append((stage,content))
            if stage=='retrieval':
                limit=int(re.search(r'Select at most (\d+)',content).group(1))
                ids=re.findall(r'^Page (\d+):',content,re.M)[:limit]
                raw='<selected_pages>'+','.join(ids)+'</selected_pages>'
            elif stage=='qa':
                raw='<query_update>seek 2021 value elsewhere</query_update>'
            elif stage=='controller':
                raw=json.dumps(dict(action='search',next_pages=[],current_support=[],
                    coverage_complete=False,unresolved_requirements=['2021 value'],remaining_risk=[],
                    rationale='missing operand',uncertainty_reason='insufficient_evidence'))
            else:
                raw='<answer>Not answerable</answer>'
            return raw,dict(stage=stage,raw=raw,usage={'total_tokens':1},finish_reason='stop',
                            pages=pages,image_mapping=hashes)
        def images(doc,pages,*args):
            return sorted(pages),['AA==']*len(pages),[{'page':p,'sha256':'stub'} for p in sorted(pages)]
        with contextlib.redirect_stdout(io.StringIO()), tempfile.TemporaryDirectory() as tmp,patch('openai.OpenAI',return_value=object()),\
             patch('src.t015.run_t015.call_model',side_effect=call),\
             patch('src.t015.run_t015.images_for_pages',side_effect=images),\
             patch('src.t015.run_t015.page_count',return_value=100000):
            sys.argv=['run_cycles','--max-cycles',str(budget),'--page-budget',str(page_budget),
                      '--force-cycles','--sample-ids',f'mmlb-{index:04d}','--output-dir',tmp,'--model','stub']
            main()
            row=json.loads((Path(tmp)/'traces.jsonl').read_text())
        assert not row['error'],row
        assert row['completed_cycles']==expected
        assert len(row['calls'])==3*expected+1
        assert len([c for c in row['calls'] if c['stage']=='finalization'])==1
        assert row['question']==samples[index]['question']
        retrieval_prompts=[p for stage,p in prompts if stage=='retrieval']
        assert all('seek 2021 value elsewhere' in p for p in retrieval_prompts[1:])
        assert row['rounds'][0]['pages']==sorted(row['rounds'][0]['new_pages'])
        assert len(row['visited_pages'])==5+2*(expected-1)
        outputs.append(dict(max_cycles=budget,page_budget=page_budget,completed_cycles=expected,
                            calls=len(row['calls']),stop_reason=row['stop_reason']))
    print(json.dumps(dict(no_network=True,stub_model=True,checks=outputs),indent=2))


if __name__=='__main__':
    run()
