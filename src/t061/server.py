"""Minimal OpenAI-style Qwen3.5 multimodal server; one serialized GPU request.

Transformers SDPA is used because the migrated driver does not support the
previous machine's vLLM/CUDA installation. No grammar-constrained JSON decoder
is applied; response_format is accepted as a requested output contract only.
"""
from __future__ import annotations

import argparse
import base64
import io
import threading
import time
import uuid


def normalize_messages(messages):
    """Normalize every role to the content-block protocol the processor expects."""
    from PIL import Image
    result = []
    for msg in messages:
        content = msg.get('content', '')
        if isinstance(content, str):
            result.append({'role':msg['role'], 'content':[{'type':'text','text':content}]})
            continue
        parts = []
        for part in content:
            kind = part.get('type')
            if kind == 'text':
                parts.append({'type':'text','text':part['text']})
            elif kind == 'image_url':
                url = part['image_url']['url']
                if not url.startswith('data:image/') or ';base64,' not in url:
                    raise ValueError('Only inline base64 document images are accepted')
                data = base64.b64decode(url.split(';base64,', 1)[1], validate=True)
                image = Image.open(io.BytesIO(data)).convert('RGB')
                parts.append({'type':'image','image':image})
            else:
                raise ValueError('Unsupported content type: '+str(kind))
        result.append({'role':msg['role'],'content':parts})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--model-alias', default='docmemo-model')
    parser.add_argument('--port', type=int, default=8061)
    parser.add_argument('--max-model-len', type=int, default=16384)
    args = parser.parse_args()
    import torch
    from fastapi import FastAPI, HTTPException
    import transformers
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    import uvicorn

    torch.set_num_threads(4)
    processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(args.model,
        dtype=torch.bfloat16, device_map='cuda:0', attn_implementation='sdpa',
        local_files_only=True).eval()
    print({'backend':'transformers','version':transformers.__version__,
        'torch':torch.__version__, 'model':args.model, 'attention':'sdpa',
        'json_constraint':'prompt_only', 'memory_allocated':torch.cuda.memory_allocated()}, flush=True)
    lock = threading.Lock()
    app = FastAPI()

    @app.get('/health')
    def health(): return {'status':'ok'}

    @app.get('/v1/models')
    def models():
        return {'object':'list','data':[{'id':args.model_alias,'object':'model',
            'root':args.model,'max_model_len':args.max_model_len,'backend':'transformers_sdpa'}]}

    @app.post('/v1/chat/completions')
    def completion(body: dict):
        if body.get('model') != args.model_alias:
            raise HTTPException(400, 'Unknown model alias')
        if body.get('stream'):
            raise HTTPException(400, 'Streaming unsupported in this controlled runner')
        with lock:
            try:
                started = time.monotonic()
                messages = normalize_messages(body['messages'])
                inputs = processor.apply_chat_template(messages, tokenize=True,
                    add_generation_prompt=True, return_dict=True, return_tensors='pt',
                    enable_thinking=False)
                inputs = inputs.to('cuda:0')
                input_len = inputs['input_ids'].shape[1]
                max_tokens = int(body.get('max_tokens', 2048))
                if not 1 <= max_tokens <= 2048:
                    raise ValueError('Output budget outside [1, 2048]')
                if input_len+max_tokens > args.max_model_len:
                    raise ValueError(f'Context budget exceeded: {input_len}+{max_tokens}>{args.max_model_len}')
                torch.manual_seed(int(body.get('seed', 0)))
                temp = float(body.get('temperature', 0))
                kwargs = dict(max_new_tokens=max_tokens, do_sample=temp > 0,
                    use_cache=True, pad_token_id=processor.tokenizer.pad_token_id)
                if temp > 0: kwargs['temperature'] = temp
                with torch.inference_mode():
                    generated = model.generate(**inputs, **kwargs)
                output_ids = generated[0, input_len:]
                num_output = len(output_ids)
                text = processor.decode(output_ids, skip_special_tokens=True)
                eos = model.generation_config.eos_token_id
                eos = set(eos if isinstance(eos, list) else [eos])
                stopped = bool(num_output and int(output_ids[-1]) in eos)
                reason = 'stop' if stopped or num_output < max_tokens else 'length'
                print({'input_tokens':input_len,'output_tokens':num_output,
                    'finish_reason':reason,'seconds':time.monotonic()-started}, flush=True)
                return {'id':'chatcmpl-'+uuid.uuid4().hex,'object':'chat.completion',
                    'created':int(time.time()),'model':args.model_alias,
                    'choices':[{'index':0,'message':{'role':'assistant','content':text},'finish_reason':reason}],
                    'usage':{'prompt_tokens':input_len,'completion_tokens':num_output,
                        'total_tokens':input_len+num_output},
                    'backend_metadata':{'backend':'transformers_sdpa','response_format':'prompt_only'}}
            except Exception as exc:
                if isinstance(exc, torch.cuda.OutOfMemoryError):
                    torch.cuda.empty_cache()
                raise HTTPException(400, str(exc)) from exc

    uvicorn.run(app, host='127.0.0.1', port=args.port, log_level='info', workers=1)


if __name__ == '__main__': main()
