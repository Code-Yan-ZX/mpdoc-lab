import json
from src.t019.common import *
from src.t019.io import call,tokenize
from src.t019.response import analyze,contract_checks

def main():
    write(OUT/'extraction_contract_cases.json',contract_checks())
    prompts=['What is 17 times 23? Return the result in <answer> tags.',
        'A shop has 12 boxes, each with 8 pens. It sells 37 pens, then adds 3 boxes of 8 pens. How many pens remain? Return the result in <answer> tags.',
        'All blue objects are round. No round object is square. Can a blue object be square? Explain and return the conclusion in <answer> tags.']
    results=[]
    for i,prompt in enumerate(prompts):
        base=dict(model='docmemo-model',messages=[dict(role='user',content=prompt)],max_tokens=2048,temperature=.1,top_p=.001,repetition_penalty=1.05,seed=20261019+i)
        if i==0:
            tok=tokenize('probe_default',base)
            write(OUT/'default_template_probe.json',tok)
        for enabled in [False,True]:
            payload=dict(base,chat_template_kwargs=dict(enable_thinking=enabled))
            tok=tokenize(f'probe_{i}_{enabled}',payload)
            result=call(f'toggle:{i}:{enabled}',payload)
            assert result['success'],result
            response=result['response'];c=response['choices'][0];s=c['message'].get('content') or ''
            obs=analyze(s,enabled,c['finish_reason'])
            suffix=''.join(tok['last_token_strs'] or [])
            expected='<think>\n' if enabled else '<think>\n\n</think>\n\n'
            # Decoded token strings may be byte escaped; compare exact token suffix using local tokenizer later.
            results.append(dict(i=i,enabled=enabled,tokenize=tok,request_id=result['request_id'],content=s,message_keys=list(c['message']),usage=response.get('usage'),finish_reason=c['finish_reason'],analysis=obs))
    # Response-level mechanism: all enabled close thinking; disabled have no generated thinking markers.
    passed=all('</think>' in r['content'] and not r['analysis']['thinking_unfinished'] for r in results if r['enabled']) and all('</think>' not in r['content'] and '<think>' not in r['content'] for r in results if not r['enabled'])
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained(str(MODEL))
    for r in results:
        suffix=t.decode(r['tokenize']['last_token_ids'])
        expect='<|im_start|>assistant\n'+('<think>\n' if r['enabled'] else '<think>\n\n</think>\n\n')
        r['decoded_template_suffix']=suffix
        passed=passed and suffix.endswith(expect)
    default=t.decode(read(OUT/'default_template_probe.json')['last_token_ids'])
    passed=passed and default.endswith('<|im_start|>assistant\n<think>\n')
    write(OUT/'toggle_gate.json',dict(passed=passed,default_suffix=default,results=results,historical_inference=False))
    print(json.dumps(dict(passed=passed,requests=count('generation'))),flush=True)
    assert passed,'Unreliable thinking switch; four-cell experiment stopped'
if __name__=='__main__':main()
