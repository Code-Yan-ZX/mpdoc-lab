"""Sequential, resumable local generation. Public inputs only; fixed base merger."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time

from .core import (ART, OUT, ROOT, MODEL, SEED, EXTRACT_PROMPT, append, apply_output,
                   canonical, digest, merge_prompt, parse_json, repair_prompt,
                   rows, save, sha, semantic_records)

PUBLIC_FIELDS = ('question', 'doc_id', 'predicted_answer', 'qa_raw',
                 'actual_qa_pages', 'actual_qa_images', 'qa_question_used')
CONDITIONS = ('ordinary_data', 'intervention_data')
MODES = ('rewrite', 'patch')


def adapter_digest(name):
    path = ART / 'adapters' / name
    return digest({p.name: sha(p) for p in path.glob('*') if p.is_file()})


def public_case(case):
    value = case['method_input'] if 'method_input' in case else case
    return {k: value[k] for k in PUBLIC_FIELDS}


def build_extract_prompt(case):
    public = public_case(case)
    return (EXTRACT_PROMPT + '\nOriginal question: ' + public['question'] +
            '\nSaved final answer:\n' + public['predicted_answer'] +
            '\nSaved QA raw (last 24000 characters):\n' + public['qa_raw'][-24000:])


def build_repair_prompt(case, records, mode):
    public = public_case(case)
    return repair_prompt(public['question'], records, mode, public['actual_qa_pages'])


def verify_freeze():
    frozen = json.loads((OUT / 'freeze.json').read_text())
    for name, expected in frozen['files'].items():
        path = Path(name) if Path(name).is_absolute() else ROOT / name
        expected = expected.get('sha256') if isinstance(expected, dict) else expected
        if sha(path) != expected:
            raise ValueError('Frozen input changed: ' + name)
    return frozen


class Engine:
    def __init__(self, adapters=False):
        import torch
        from .train import load_model
        self.torch = torch
        self.freeze_sha256 = sha(OUT / 'freeze.json')
        torch.set_num_threads(8)
        self.model, self.processor = load_model(str(MODEL), device='cuda:0')
        self.adapter_hashes = {}
        if adapters:
            from peft import PeftModel
            for index, name in enumerate(CONDITIONS):
                path = ART / 'adapters' / name
                if index == 0:
                    self.model = PeftModel.from_pretrained(self.model, path, adapter_name=name,
                                                         is_trainable=False)
                else:
                    self.model.load_adapter(path, adapter_name=name, is_trainable=False)
                self.adapter_hashes[name] = adapter_digest(name)
        self.model.eval()
        self.cache = {r['request_fingerprint']: r for r in rows(OUT / 'generation_responses.jsonl')}
        journal = rows(OUT / 'generation_requests.jsonl')
        ended = {r['request_id'] for r in journal if r['event'] == 'end'}
        unsettled = [r['request_id'] for r in journal if r['event'] == 'start' and r['request_id'] not in ended]
        if unsettled:
            raise RuntimeError('Unsettled local calls require explicit recovery: ' + str(unsettled))
        self.request_number = max((r.get('request_id', 0) for r in journal), default=0)

    def call(self, prompt, images, adapter, max_tokens, label, seed=SEED):
        from PIL import Image
        image_info = [{k: r[k] for k in ('path', 'sha256', 'physical_page') if k in r} for r in images]
        spec = dict(model=str(MODEL), adapter=adapter,
                    freeze_sha256=self.freeze_sha256,
                    generation_environment_sha256=(sha(OUT / 'generation_environment.json')
                        if (OUT / 'generation_environment.json').exists() else None),
                    adapter_sha256=self.adapter_hashes.get(adapter), prompt=prompt,
                    images=image_info, max_tokens=max_tokens, temperature=0, seed=seed,
                    max_pixels=512*512, min_pixels=256*256, native_thinking=False)
        fingerprint = digest(spec)
        if fingerprint in self.cache:
            value = dict(self.cache[fingerprint], cache_reused=True)
            append(OUT / 'generation_logical_calls.jsonl', dict(label=label,
                   request_fingerprint=fingerprint, physical_request_id=value['request_id'], reused=True))
            return value
        self.request_number += 1
        request_id = self.request_number
        append(OUT / 'generation_requests.jsonl', dict(event='start', request_id=request_id,
               label=label, unix=time.time(), request_fingerprint=fingerprint, spec=spec))
        started = time.monotonic()
        try:
            content = []
            for item in images:
                if sha(item['path']) != item['sha256']:
                    raise ValueError('Source image changed')
                with Image.open(item['path']) as im:
                    content.append({'type': 'image', 'image': im.convert('RGB').copy()})
            content.append({'type': 'text', 'text': prompt})
            messages = [{'role': 'user', 'content': content}]
            inputs = self.processor.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                return_tensors='pt', enable_thinking=False)
            inputs = inputs.to('cuda:0')
            length = inputs['input_ids'].shape[-1]
            if length > 24576:
                raise ValueError('Input exceeds frozen 24576-token capacity')
            if adapter != 'base':
                self.model.set_adapter(adapter)
                context = nullcontext()
            else:
                context = self.model.disable_adapter() if self.adapter_hashes else nullcontext()
            self.torch.manual_seed(seed)
            self.torch.cuda.reset_peak_memory_stats()
            with context, self.torch.inference_mode():
                output = self.model.generate(**inputs, max_new_tokens=max_tokens,
                                             do_sample=False, use_cache=True)
            generated = output[0, length:]
            text = self.processor.tokenizer.decode(generated, skip_special_tokens=True)
            value = dict(request_id=request_id, label=label, request_fingerprint=fingerprint,
                         text=text, prompt_tokens=length, completion_tokens=len(generated),
                         finish_reason='length' if len(generated) >= max_tokens else 'stop',
                         num_images=len(images), seconds=time.monotonic()-started,
                         peak_memory_bytes=self.torch.cuda.max_memory_allocated(),
                         adapter=adapter, cache_reused=False)
            append(OUT / 'generation_responses.jsonl', value)
            append(OUT / 'generation_requests.jsonl', dict(event='end', request_id=request_id,
                   request_fingerprint=fingerprint, success=True, unix=time.time()))
            self.cache[fingerprint] = value
            append(OUT / 'generation_logical_calls.jsonl', dict(label=label,
                   request_fingerprint=fingerprint, physical_request_id=request_id, reused=False))
            del inputs, output, generated
            self.torch.cuda.empty_cache()
            return value
        except Exception as exc:
            append(OUT / 'generation_requests.jsonl', dict(event='end', request_id=request_id,
                   request_fingerprint=fingerprint, success=False, unix=time.time(),
                   seconds=time.monotonic()-started, error_type=type(exc).__name__,
                   error=str(exc)[:1200]))
            self.torch.cuda.empty_cache()
            raise


def selected(split):
    return [r for r in rows(OUT / 'case_candidates.jsonl') if split == 'all' or r['split'] == split]


def extract(args):
    verify_freeze()
    old = rows(OUT / 'drafts.jsonl')
    expected = {r['case_id']: digest(public_case(r)) for r in selected('all')}
    for r in old:
        if r['method_input_sha256'] != expected[r['case_id']]:
            raise ValueError('Resumed draft input identity mismatch')
    done = {r['case_id'] for r in old}
    jobs = [r for r in selected(args.split) if r['case_id'] not in done]
    if not jobs:
        return
    engine = Engine()
    for case in jobs:
        public = public_case(case)
        response = engine.call(build_extract_prompt(public), [], 'base', 2048,
                               'extract:' + case['case_id'])
        error = None
        try:
            if response['finish_reason'] == 'length':
                raise ValueError('Draft output truncated')
            records = canonical(parse_json(response['text'])['records'])
            if len(records) > 8:
                raise ValueError('Draft exceeds eight-record capacity')
        except (ValueError, KeyError, TypeError) as exc:
            records = []; error = str(exc)
        result = dict(case_id=case['case_id'], method_input_sha256=digest(public),
                      records=records, parse_error=error,
                      request_fingerprint=response['request_fingerprint'])
        append(OUT / 'drafts.jsonl', result)
        print(json.dumps({'event': 'draft_complete', 'case_id': case['case_id'],
                          'records': len(records), 'parse_error': error}), flush=True)


def answer_text(text):
    import re
    matches = re.findall(r'<answer>(.*?)</answer>', text, flags=re.S)
    if not matches:
        raise ValueError('Missing final answer tag')
    value = matches[-1].strip()
    if not value:
        raise ValueError('Empty final answer')
    return value


def evaluate(args):
    verify_freeze()
    drafts = {r['case_id']: r for r in rows(OUT / 'drafts.jsonl')}
    old = rows(OUT / 'results.jsonl')
    expected = {r['case_id']: digest(public_case(r)) for r in selected('all')}
    for r in old:
        if (r['method_input_sha256'] != expected[r['case_id']] or
            r['freeze_sha256'] != sha(OUT / 'freeze.json') or
            r['adapter_sha256'] != adapter_digest(r['condition']) or
            r['draft_sha256'] != digest(drafts[r['case_id']]['records'])):
            raise ValueError('Resumed result provenance mismatch')
    done = {(r['case_id'], r['arm']) for r in old}
    cases = selected(args.split)
    if all((c['case_id'], f'{condition}:{mode}') in done for c in cases
           for condition in CONDITIONS for mode in MODES):
        return
    engine = Engine(adapters=True)
    for index, case in enumerate(cases):
        public = public_case(case); cid = case['case_id']
        draft = drafts[cid]
        if draft['method_input_sha256'] != digest(public):
            raise ValueError('Draft public input identity mismatch: ' + cid)
        # A balanced, fixed rotation avoids always warming one adapter first.
        arms = [(c, m) for c in CONDITIONS for m in MODES]
        arms = arms[index % 4:] + arms[:index % 4]
        for condition, mode in arms:
            arm = f'{condition}:{mode}'
            if (cid, arm) in done:
                continue
            base = dict(case_id=cid, sample_id=case['sample_id'], split=case['split'],
                        arm=arm, condition=condition, mode=mode,
                        method_input_sha256=digest(public),
                        freeze_sha256=sha(OUT / 'freeze.json'),
                        adapter_sha256=adapter_digest(condition),
                        draft_sha256=digest(draft['records']))
            record_error = draft['parse_error']
            responses = []
            after = canonical(draft['records'])
            prediction = public['predicted_answer']
            if not record_error:
                response = engine.call(build_repair_prompt(public, draft['records'], mode),
                                       public['actual_qa_images'], condition, 2048,
                                       f'repair:{cid}:{arm}')
                responses.append(response['request_fingerprint'])
                try:
                    if response['finish_reason'] == 'length':
                        raise ValueError('Repair output truncated')
                    after = apply_output(draft['records'], parse_json(response['text']), mode,
                                         public['actual_qa_pages'])
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    record_error = str(exc)
            changed = after != canonical(draft['records'])
            semantic_changed = semantic_records(after) != semantic_records(draft['records'])
            merge_error = None
            if not record_error and semantic_changed:
                response = engine.call(merge_prompt(public['question'], after), [], 'base', 2048,
                                       f'merge:{cid}:{arm}')
                responses.append(response['request_fingerprint'])
                try:
                    if response['finish_reason'] == 'length':
                        raise ValueError('Merge output truncated')
                    prediction = answer_text(response['text'])
                except ValueError as exc:
                    merge_error = str(exc)
            result = dict(base, records=after, ledger_changed=changed, semantic_changed=semantic_changed,
                          predicted_answer=prediction, execution_status='success',
                          repair_parse_error=record_error, merge_error=merge_error,
                          original_preserved=prediction == public['predicted_answer'],
                          request_fingerprints=responses)
            append(OUT / 'results.jsonl', result)
            print(json.dumps({'event': 'repair_complete', 'case_id': cid, 'arm': arm,
                              'changed': changed, 'error': record_error or merge_error,
                              'original_preserved': result['original_preserved']}), flush=True)


def smoke(args):
    verify_freeze()
    sample = rows(OUT / 'training/ordinary_val.jsonl')[0]
    engine = Engine()
    response = engine.call(sample['prompt'], [{'path': sample['image_path'],
                           'sha256': sha(sample['image_path']), 'physical_page': 1}],
                           'base', 256, 'smoke:synthetic_base')
    save(OUT / 'smoke.json', dict(passed=bool(response['text'].strip()), response=response,
                                note='Real base-model transport/template smoke, not quality measurement'))
    print(json.dumps({'smoke': 'completed', 'completion_tokens': response['completion_tokens'],
                      'seconds': response['seconds']}), flush=True)


def synthetic_eval(args):
    verify_freeze()
    done = {(r['condition'], r['id']) for r in rows(OUT / 'synthetic_results.jsonl')}
    engine = Engine(adapters=True)
    for condition in CONDITIONS:
        # Both adapters receive the identical intervention validation inputs.
        for sample in rows(OUT / 'training/intervention_val.jsonl'):
            if (condition, sample['id']) in done:
                continue
            response = engine.call(sample['prompt'], [{'path': sample['image_path'],
                'sha256': sha(sample['image_path']), 'physical_page': 1}], condition, 2048,
                f'synthetic:{condition}:{sample["id"]}')
            error = None; recovered = False
            try:
                if response['finish_reason'] == 'length':
                    raise ValueError('Synthetic output truncated')
                actual = apply_output(sample['metadata']['draft'], parse_json(response['text']),
                                      sample['metadata']['output_mode'], [1])
                expected = canonical(sample['metadata']['correct_records'])
                # Evidence prose can differ; exact semantic bindings are scored.
                projection = lambda facts: [{k: v for k, v in r.items() if k != 'evidence'} for r in facts]
                recovered = projection(actual) == projection(expected)
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                error = str(exc)
            append(OUT / 'synthetic_results.jsonl', dict(condition=condition, id=sample['id'],
                   source_id=sample['source_id'], recovered=recovered, parse_error=error,
                   request_fingerprint=response['request_fingerprint']))
    print(json.dumps({'synthetic_results': len(rows(OUT / 'synthetic_results.jsonl'))}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('smoke', 'extract', 'evaluate', 'synthetic-eval'))
    p.add_argument('--split', choices=('dev', 'confirm', 'all'), default='all')
    args = p.parse_args()
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    if os.environ['CUDA_VISIBLE_DEVICES'] != '0':
        raise ValueError('T030 runtime is restricted to physical GPU 0')
    {'smoke': smoke, 'extract': extract, 'evaluate': evaluate,
     'synthetic-eval': synthetic_eval}[args.action](args)


if __name__ == '__main__':
    main()
