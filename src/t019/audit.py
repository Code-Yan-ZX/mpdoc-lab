"""Read-only evidence snapshots; never infer historical kwargs from current probes."""
import importlib.metadata
import re
import subprocess
from collections import Counter
from src.t019.common import *

def main():
    dest=OUT/'evidence';dest.mkdir(exist_ok=True)
    paths=['serve_qwen35.sh','run_R2.sh','run_sd_official.sh','run_sd_shard.sh']
    evidence=[]
    for name in paths:
        p=Path('/home/yzx/doct/artifacts')/name
        target=dest/name;target.write_text(p.read_text())
        evidence.append(dict(path=str(p),sha256=sha(p),snapshot=str(target.relative_to(ROOT)),kind='retained_script_not_historical_HTTP'))
    for rel in ['chat_template.jinja','config.json','tokenizer_config.json','preprocessor_config.json']:
        p=MODEL/rel;(dest/rel).write_bytes(p.read_bytes())
    weights={p.name:sha(p) for p in sorted(MODEL.glob('*')) if p.is_file()}
    pkgs={p:importlib.metadata.version(p) for p in ['vllm','transformers','torch','openai','httpx','pymupdf']}
    def package_version(env,pkg):
        return subprocess.check_output([f'/home/yzx/doct/artifacts/envs/{env}/bin/python','-c',f'import importlib.metadata; print(importlib.metadata.version({pkg!r}))'],text=True).strip()
    official=Path('/home/yzx/doct/artifacts/SimpleDoc')
    diffs={}
    for p in ['modules/step03_target_page_qa.py','agent/reasoning_agent.py','prompts/doc_qa_prompt.txt','utils/openai_helper.py']:
        diffs[p]=dict(local_sha256=sha(ROOT/p),official_current_sha256=sha(official/p),same=sha(ROOT/p)==sha(official/p))
    gen=read(ROOT/'research/results/T018/generation_requests.jsonl')
    hist=[]
    starts={r['request_id']:r for r in gen if r['event']=='request_start'}
    for r in gen:
        if r['event']!='request_end' or not r.get('success'):continue
        start=starts[r['request_id']];response=r['response'];c=response['choices'][0];m=c['message'];s=m.get('content') or ''
        hist.append(dict(request_id=r['request_id'],label=r['label'],thinking_override=start['payload'].get('extra_body',{}).get('chat_template_kwargs','absent'),finish_reason=c['finish_reason'],usage=response.get('usage'),message_keys=list(m),content_has_think_close='</think>' in s,content_has_think_open='<think>' in s))
    write(OUT/'t018_response_inventory.jsonl',hist)
    versions=dict(current_service_env=pkgs,current_official_client_env={p:package_version('docmemo',p) for p in ['transformers','openai']},historical_client_versions='current_env_only_not_historical_pin')
    write(OUT/'history_audit.json',dict(versions=versions,model_files=weights,model_revision='local files; no historical per-request revision pin',sources=evidence,official_current_diffs=diffs,t018_usage_rows=len(hist),t018_reasoning_close=sum(r['content_has_think_close'] for r in hist),t018_thinking_requests=Counter(str(r['thinking_override']) for r in hist),historical_unknowns=['T002/T003 actual QA HTTP payloads, effective thinking and image/text bytes','historical tokenizer/template exact bytes and per-request server-process binding','historical QA raw fields/usage/finish and remaining generation capacity'],evaluator_sha256=sha(ROOT/'evaluation/evaluate_responses.py'),git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()))
    print(json.dumps(dict(versions=versions,model_files_count=len(weights),t018_rows=len(hist),t018_think_close=sum(r['content_has_think_close'] for r in hist),diffs=diffs),ensure_ascii=False))
if __name__=='__main__':main()
