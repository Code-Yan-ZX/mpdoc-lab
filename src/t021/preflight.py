"""Check actual native-off template suffix and terminal extraction before scoring."""
import json
from pathlib import Path
import httpx
from src.t021.prepare import OUT
from src.t021.response import contract_checks


def main():
    payload = dict(model='docmemo-model', messages=[dict(role='user', content='What is 17 times 23? Return <answer>the result</answer>.')],
                   max_tokens=16384, chat_template_kwargs=dict(enable_thinking=False))
    with httpx.Client(trust_env=False, timeout=30) as client:
        info = client.get('http://127.0.0.1:8044/v1/models')
        info.raise_for_status()
        response = client.post('http://127.0.0.1:8044/tokenize', json=payload)
        response.raise_for_status()
        tokenized = response.json()
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('/home/yzx/doct/artifacts/models/Qwen3.5-9B', local_files_only=True)
    suffix = tokenizer.decode(tokenized['tokens'][-32:])
    expected = '<|im_start|>assistant\n<think>\n\n</think>\n\n'
    assert suffix.endswith(expected), repr(suffix)
    result = dict(passed=True, actual_native_off_template_suffix=suffix,
                  token_count=tokenized.get('count'), max_tokens=16384, context=131072,
                  models=info.json(), parser_checks=contract_checks(),
                  generation_requests=0, historical_inference=False)
    (OUT / 'preflight.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps(dict(passed=True, suffix=suffix)), flush=True)


if __name__ == '__main__':
    main()
