"""Real matched-data LoRA training and local evaluation for T060 idea 5.

answer: CE on exactly the same original/transformed pairs as equivariance.
equivariance: that CE plus digit-permutation-aligned consistency. The first
view is a stop-gradient teacher, so two full backward graphs need not coexist.
Importing this module is CPU-only; CUDA is touched only by train/evaluate.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import random
import time

from .synth_t060 import ART, DIGITS, SEED, check_data, prepare, read_jsonl, sha, write_json

MODEL = '/home/yzx/doct/artifacts/models/Qwen3.5-9B'
PLAN = Path(__file__).resolve().parents[2] / 'research/results/T060/plan.json'
CONDITIONS = ('base', 'answer', 'equivariance')


def processor_for(model_path=MODEL, max_pixels=512*512):
    from src.t030.train import load_processor
    return load_processor(model_path, max_pixels)


def digit_token_ids(processor):
    ids = [processor.tokenizer.encode(d, add_special_tokens=False) for d in DIGITS]
    if any(len(x) != 1 for x in ids) or len({x[0] for x in ids}) != len(DIGITS):
        raise ValueError('This tokenizer does not support the declared single-token digit mapping')
    return [x[0] for x in ids]


def row_messages(row):
    return [{'role': 'user', 'content': [*[{'type': 'image'} for _ in row['image_paths']],
                                         {'type': 'text', 'text': row['prompt']}]}]


def images_for(row):
    from PIL import Image
    images = []
    if not 1 <= len(row['image_paths']) <= 5:
        raise ValueError('Image budget exceeded')
    for path in row['image_paths']:
        with Image.open(path) as image:
            images.append(image.convert('RGB'))
    return images


def encode_row(processor, row, max_length=4096):
    import torch
    messages = row_messages(row)
    prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
    full_text = processor.apply_chat_template(messages + [{'role': 'assistant', 'content': row['answer']}],
                                               tokenize=False, add_generation_prompt=False, enable_thinking=False)
    if not full_text.startswith(prompt_text):
        raise ValueError('Chat template changed the prompt prefix')
    images = images_for(row)
    encoded = processor(text=[full_text], images=images, return_tensors='pt')
    prompt = processor(text=[prompt_text], images=images, return_tensors='pt')
    start = prompt['input_ids'].shape[1]
    ids = encoded['input_ids']
    if not torch.equal(ids[:, :start], prompt['input_ids']):
        raise ValueError('Tokenized prompt is not an exact prefix')
    if ids.shape[1] > max_length:
        raise ValueError(f"{row['id']}: sequence exceeds {max_length}; truncation is forbidden")
    eos_positions = (ids[0, start:] == processor.tokenizer.eos_token_id).nonzero().flatten()
    if len(eos_positions) != 1:
        raise ValueError('Expected exactly one answer end-of-turn')
    end = start + int(eos_positions[0]) + 1
    targets = ids[:, start:end].clone()
    digits = digit_token_ids(processor)
    positions = [i for i, token in enumerate(targets[0].tolist()) if token in digits]
    expected = json.loads(row['answer'])['answer']
    if len(positions) != len(expected) or ''.join(DIGITS[digits.index(int(targets[0,i]))] for i in positions) != expected:
        raise ValueError('Answer digit-token alignment failed')
    return dict(encoded), targets, torch.arange(start-1, end-1), positions, {
        'id': row['id'], 'sequence_tokens': ids.shape[1], 'prompt_tokens': start,
        'target_tokens': end-start, 'images': len(images),
        'image_grid_thw': encoded['image_grid_thw'].tolist()}


def aligned_pair_loss(left_logits, right_logits, mapping, digits=DIGITS):
    """Symmetric KL on answer-digit distributions after the lawful label map.

    Callers detach the left distribution; gradients flow through the right.
    CE on both views prevents constant/uniform predictions satisfying the pair
    term by themselves. No reference answer is used at inference time.
    """
    import torch
    import torch.nn.functional as F
    if set(mapping) != set(digits) or set(mapping.values()) != set(digits):
        raise ValueError('Answer mapping must be a bijection')
    if left_logits.shape != right_logits.shape or left_logits.shape[-1] != len(digits):
        raise ValueError('Pair digit shapes disagree')
    permutation = torch.tensor([digits.index(mapping[d]) for d in digits], device=right_logits.device)
    log_p = F.log_softmax(left_logits.float(), dim=-1)
    log_q = F.log_softmax(right_logits.float().index_select(-1, permutation), dim=-1)
    p, q = log_p.exp(), log_q.exp()
    return .5 * ((p*(log_p-log_q)).sum(-1) + (q*(log_q-log_p)).sum(-1)).mean()


def frozen_binding(args):
    from .common import load_plan
    _, plan_hash = load_plan(args.manifest)
    return {'plan_path': str(Path(args.manifest).resolve()), 'plan_sha256': plan_hash,
            'data_manifest_sha256': sha(Path(args.artifact_root)/'data_manifest.json')}


def check(args):
    import torch
    result = check_data(args.artifact_root)
    if args.encode:
        processor = processor_for(args.model, args.max_pixels)
        counts = {'train': 0, 'test': 0}
        total = 0
        for split in ('train', 'test'):
            for pair in read_jsonl(Path(args.artifact_root)/f'{split}_pairs.jsonl'):
                left = encode_row(processor, pair['left'], args.max_length)[4]
                right = encode_row(processor, pair['right'], args.max_length)[4]
                if left['sequence_tokens'] != right['sequence_tokens'] or left['target_tokens'] != right['target_tokens']:
                    raise ValueError('Transformed views violate matched token count')
                counts[split] += 1
                total += left['sequence_tokens'] + right['sequence_tokens']
        result.update(encoded_pairs=counts, total_sequence_tokens=total,
                      digit_token_ids=digit_token_ids(processor))
    if torch.cuda.is_initialized():
        raise RuntimeError('CPU validation unexpectedly initialized CUDA')
    result['cuda_initialized'] = False
    write_json(Path(args.artifact_root)/('encoding_check.json' if args.encode else 'data_check.json'), result)
    return result


def train(args):
    import torch
    import torch.nn.functional as F
    from src.t030.train import attach_lora, load_model, versions
    if args.condition not in ('answer', 'equivariance'):
        raise ValueError('Train condition must be answer or equivariance')
    if min(args.steps, args.grad_accum, args.rank, args.last_n_layers) <= 0:
        raise ValueError('Invalid training budget')
    root = Path(args.artifact_root)
    check_data(root)
    frozen = frozen_binding(args)
    pairs = read_jsonl(root/'train_pairs.jsonl')
    if any(p['split'] != 'train' for p in pairs):
        raise ValueError('Held-out training leakage')
    output = Path(args.output) if args.output else root/'adapters'/args.condition
    desired = {k: getattr(args, k) for k in ('condition', 'steps', 'grad_accum', 'seed', 'lr', 'rank',
                'last_n_layers', 'max_length', 'max_pixels', 'pair_weight', 'model')}
    previous = output/'run_manifest.json'
    if previous.exists():
        completed = json.loads(previous.read_text())
        if completed.get('status') == 'complete' and completed['config'] == desired and completed['binding'] == frozen:
            if sha(output/'adapter_model.safetensors') != completed['adapter_sha256']:
                raise ValueError('Completed adapter changed')
            return completed
        raise FileExistsError('Incomplete or mismatched adapter output; choose a fresh output directory')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    device = torch.device(args.device)
    if device.type != 'cuda':
        raise ValueError('9B training requires CUDA; check --encode is the CPU preflight')
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.set_device(device)
    torch.cuda.manual_seed_all(args.seed)
    processor = processor_for(args.model, args.max_pixels)
    digit_ids = digit_token_ids(processor)
    base, _ = load_model(args.model, str(device))
    model, target_names = attach_lora(base, args.rank, args.last_n_layers)
    model.train()
    base.model.visual.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    initial = [p.detach().cpu().float().clone() for p in params]
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.)
    output.mkdir(parents=True, exist_ok=True)
    manifest = {'status': 'running', 'config': desired, 'binding': frozen,
                'train_pairs_sha256': sha(root/'train_pairs.jsonl'), 'versions': versions(),
                'source_sha256': sha(__file__), 'target_modules': target_names,
                'trainable_parameters': sum(p.numel() for p in params),
                'objective': 'matched pair CE' + (' + stop-gradient teacher symmetric mapped-digit KL' if args.condition == 'equivariance' else ''),
                'same_data_as_other_arm': True, 'pair_teacher': 'original_view_stop_gradient',
                'cuda_device': torch.cuda.get_device_name(device)}
    write_json(previous, manifest)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    cursor, epoch, order = 0, -1, []
    total_sequence, total_target = 0, 0
    optimizer.zero_grad(set_to_none=True)
    with (output/'train_log.jsonl').open('w', buffering=1) as stream:
        for step in range(args.steps):
            losses, pair_losses, ids = [], [], []
            step_sequence, step_target = 0, 0
            for _ in range(args.grad_accum):
                if cursor == len(order):
                    epoch += 1
                    order = list(range(len(pairs)))
                    random.Random(args.seed + epoch).shuffle(order)
                    cursor = 0
                pair = pairs[order[cursor]]
                cursor += 1
                ids.append(pair['id'])
                teacher = None
                view_stats = []
                for side in ('left', 'right'):
                    encoded, target, positions, digit_positions, stats = encode_row(processor, pair[side], args.max_length)
                    encoded = {k: v.to(device) for k, v in encoded.items()}
                    target = target.to(device)
                    outputs = model(**encoded, logits_to_keep=positions.to(device), use_cache=False)
                    logits = outputs.logits.float()
                    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
                    local = logits[0, digit_positions][:, digit_ids]
                    loss = ce / (2 * args.grad_accum)
                    if side == 'left':
                        teacher = local.detach().clone()
                    else:
                        consistency = aligned_pair_loss(teacher, local, pair['mapping'])
                        pair_losses.append(float(consistency.detach()))
                        if args.condition == 'equivariance':
                            loss = loss + args.pair_weight * consistency / args.grad_accum
                    if not bool(torch.isfinite(loss)):
                        raise FloatingPointError('Nonfinite training loss')
                    losses.append(float(ce.detach()))
                    loss.backward()
                    step_sequence += stats['sequence_tokens']
                    step_target += stats['target_tokens']
                    view_stats.append(stats)
                    del outputs, logits, local, loss, ce, encoded, target
                    if side == 'right':
                        del consistency
                if view_stats[0]['sequence_tokens'] != view_stats[1]['sequence_tokens']:
                    raise ValueError('Pair sequence counts differ')
            gradient = torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            if step == 0 and not any(p.grad is not None and bool(p.grad.abs().sum() > 0) for p in params):
                raise RuntimeError('No nonzero LoRA gradients')
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            total_sequence += step_sequence
            total_target += step_target
            record = {'step': step+1, 'ce': sum(losses)/len(losses),
                      'pair_kl': sum(pair_losses)/len(pair_losses), 'gradient_norm': float(gradient),
                      'pair_ids': ids, 'sequence_tokens': step_sequence, 'target_tokens': step_target,
                      'elapsed_seconds': time.monotonic()-started,
                      'peak_allocated_gib': torch.cuda.max_memory_allocated(device)/2**30}
            stream.write(json.dumps(record)+'\n')
            print(json.dumps(record), flush=True)
    delta_sq = sum(float((p.detach().cpu().float()-old).square().sum()) for p, old in zip(params, initial))
    if not delta_sq > 0:
        raise RuntimeError('LoRA adapter did not change')
    if frozen_binding(args) != frozen:
        raise RuntimeError('Frozen plan/data changed during training')
    model.save_pretrained(output, safe_serialization=True, save_embedding_layers=False)
    processor.save_pretrained(output)
    manifest.update(status='complete', completed_steps=args.steps,
                    sequence_tokens=total_sequence, target_tokens=total_target,
                    parameter_delta_l2=delta_sq**.5, adapter_sha256=sha(output/'adapter_model.safetensors'),
                    elapsed_seconds=time.monotonic()-started)
    write_json(previous, manifest)
    return manifest


def render_case(case, root, page_limit=3):
    import fitz
    from PIL import Image
    forbidden = {'answer', 'reference_answer', 'gt', 'ground_truth'}
    if forbidden & set(case):
        raise ValueError('Reference-bearing case was passed to local inference')
    pages = case.get('candidate_pages', [])[:page_limit]
    if not pages:
        pages = list(range(1, min(page_limit, case['n_pages'])+1))
    paths = []
    with fitz.open(case['pdf_path']) as document:
        for p in pages:
            page = document[int(p)-1]
            scale = min(1.5, 896/max(page.rect.width, page.rect.height))
            pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
            path = Path(root)/'natural_images'/f"{case['sample_id']}-{p}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.frombytes('RGB', [pix.width, pix.height], pix.samples).save(path)
            paths.append(str(path.resolve()))
    return {'id': case['sample_id'], 'image_paths': paths,
            'prompt': 'Source pages in input order: '+str(pages)+'.\n'+case['question']+
                      '\nReturn JSON {"answer":"..."}. If the document does not support an answer, say so.'}, pages


def generate(model, processor, row, device, max_tokens=512):
    import torch
    if not 1 <= max_tokens <= 2048:
        raise ValueError('Generation cap must be 1..2048')
    text = processor.apply_chat_template(row_messages(row), tokenize=False,
                                         add_generation_prompt=True, enable_thinking=False)
    encoded = processor(text=[text], images=images_for(row), return_tensors='pt')
    n_prompt = encoded['input_ids'].shape[1]
    if n_prompt + max_tokens > 8192:
        raise ValueError('Evaluation context budget exceeded')
    encoded = {k: v.to(device) for k, v in encoded.items()}
    start = time.monotonic()
    with torch.inference_mode():
        output = model.generate(**encoded, max_new_tokens=max_tokens, do_sample=False, use_cache=True)
    generated = output[0, n_prompt:]
    response = processor.tokenizer.decode(generated, skip_special_tokens=True)
    eos = processor.tokenizer.eos_token_id
    stopped = len(generated) > 0 and (int(generated[-1]) == eos or len(generated) < max_tokens)
    return {'text': response, 'finish_reason': 'stop' if stopped else 'length',
            'usage': {'prompt_tokens': n_prompt, 'completion_tokens': len(generated),
                      'total_tokens': n_prompt+len(generated)},
            'elapsed_seconds': time.monotonic()-start}


def evaluate(args):
    import torch
    from src.t030.train import load_model
    from .common import answer_result, append
    root = Path(args.artifact_root)
    frozen = frozen_binding(args)
    conditions = list(CONDITIONS) if args.condition == 'all' else [args.condition]
    if any(c not in CONDITIONS for c in conditions):
        raise ValueError('Unknown evaluation condition')
    cases = []
    if args.cases:
        cases = [c for c in read_jsonl(args.cases) if c['split'] in args.split.split(',')]
        if args.max_cases:
            cases = cases[:args.max_cases]
    if not cases and args.synthetic_limit <= 0:
        raise ValueError('No requested evaluation cases')
    output_path = Path(args.out) if args.out else root/'results.jsonl'
    old = read_jsonl(output_path) if output_path.exists() else []
    # A completed row can be resumed only if its frozen inputs match.
    if any(r.get('vision_binding') != frozen for r in old):
        raise ValueError('Existing evaluation output has a different binding')
    done = {(r['sample_id'], r['arm']) for r in old}
    adapters = {}
    for condition in conditions:
        if condition == 'base':
            continue
        path = root/'adapters'/condition
        manifest = json.loads((path/'run_manifest.json').read_text())
        if manifest['status'] != 'complete' or manifest['binding'] != frozen or manifest['parameter_delta_l2'] <= 0:
            raise ValueError('Adapter is incomplete or belongs to a different experiment')
        if manifest['adapter_sha256'] != sha(path/'adapter_model.safetensors'):
            raise ValueError('Adapter file changed')
        adapters[condition] = path
    device = torch.device(args.device)
    if device.type != 'cuda':
        raise ValueError('9B evaluation requires CUDA')
    torch.cuda.set_device(device)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    if adapters:
        first = next(iter(adapters))
        model, _ = load_model(args.model, str(device), str(adapters[first]), first)
        for condition, path in adapters.items():
            if condition != first:
                model.load_adapter(str(path), adapter_name=condition, is_trainable=False)
    else:
        model, _ = load_model(args.model, str(device))
    processor = processor_for(args.model, args.max_pixels)
    model.eval()
    model.config.text_config.use_cache = True
    def activate(condition):
        if condition == 'base':
            return model.disable_adapter() if adapters else nullcontext()
        model.set_adapter(condition)
        return nullcontext()
    for case in cases:
        row, pages = render_case(case, root)
        for condition in conditions:
            arm = 'i5_'+condition
            if (case['sample_id'], arm) in done:
                continue
            with activate(condition):
                response = generate(model, processor, row, device, args.max_tokens)
            result = answer_result(response, trace=[response], mechanism={
                'pages': pages, 'same_inputs_across_arms': True, 'max_pixels_per_image': args.max_pixels,
                'adapter_condition': condition, 'training_data': 'procedural_only',
                'explicit_pair_loss': condition == 'equivariance'})
            result.update(sample_id=case['sample_id'], arm=arm, split=case['split'],
                          usage=response['usage'], known_failure=not result['valid'], vision_binding=frozen)
            append(output_path, result)
            done.add((case['sample_id'], arm))
            print(json.dumps({'sample_id': case['sample_id'], 'arm': arm, 'valid': result['valid']}), flush=True)
    synthetic_path = root/'synthetic_results.jsonl'
    previous_synth = read_jsonl(synthetic_path) if synthetic_path.exists() else []
    if any(r.get('vision_binding') != frozen for r in previous_synth):
        raise ValueError('Synthetic results binding changed')
    synth_done = {(r['pair_id'], r['condition']) for r in previous_synth}
    if args.synthetic_limit:
        check_data(root)
        pairs = read_jsonl(root/'test_pairs.jsonl')[:args.synthetic_limit]
        for pair in pairs:
            for condition in conditions:
                if (pair['id'], condition) in synth_done:
                    continue
                predictions = {}
                responses = []
                for side in ('left', 'right'):
                    with activate(condition):
                        response = generate(model, processor, pair[side], device, min(args.max_tokens, 128))
                    result = answer_result(response)
                    predictions[side] = result['answer'] if result['valid'] else None
                    responses.append(response)
                a, b = predictions['left'], predictions['right']
                equivariant = bool(a and b and all(d in pair['mapping'] for d in a) and
                                   ''.join(pair['mapping'][d] for d in a) == b)
                record = {'pair_id': pair['id'], 'condition': condition, 'split': 'synthetic_test',
                          'kind': pair['kind'], 'predictions': predictions,
                          'correct_both': all(predictions[s] == json.loads(pair[s]['answer'])['answer'] for s in ('left','right')),
                          'mapping_consistent': equivariant, 'trace': responses, 'vision_binding': frozen}
                append(synthetic_path, record)
                synth_done.add((pair['id'], condition))
    if frozen_binding(args) != frozen:
        raise RuntimeError('Frozen inputs changed during evaluation')
    return {'status': 'complete', 'results_path': str(output_path), 'cases': len(cases),
            'conditions': conditions, 'synthetic_pairs': args.synthetic_limit}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['prepare', 'check', 'train', 'evaluate'])
    p.add_argument('--artifact-root', default=str(ART))
    p.add_argument('--manifest', default=str(PLAN))
    p.add_argument('--model', default=MODEL)
    p.add_argument('--condition', choices=[*CONDITIONS, 'all'], default='all')
    p.add_argument('--train-count', type=int, default=128)
    p.add_argument('--test-count', type=int, default=32)
    p.add_argument('--encode', action='store_true')
    p.add_argument('--steps', '--max-steps', type=int, default=64)
    p.add_argument('--grad-accum', type=int, default=2, help='Pairs per optimizer step (two examples each)')
    p.add_argument('--seed', type=int, default=SEED)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--rank', type=int, default=8)
    p.add_argument('--last-n-layers', type=int, default=8)
    p.add_argument('--pair-weight', type=float, default=.1)
    p.add_argument('--max-length', type=int, default=4096)
    p.add_argument('--max-pixels', type=int, default=512*512)
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--output')
    p.add_argument('--cases')
    p.add_argument('--out')
    p.add_argument('--split', default='formal')
    p.add_argument('--max-cases', type=int, default=0)
    p.add_argument('--synthetic-limit', type=int, default=0)
    p.add_argument('--max-tokens', type=int, default=512)
    return p


def main():
    args = parser().parse_args()
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    if args.command in ('prepare', 'check'):
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    if args.command == 'prepare':
        result = prepare(args.artifact_root, args.train_count, args.test_count)
        result = {k: v for k, v in result.items() if k != 'files'}
    elif args.command == 'check':
        result = check(args)
    elif args.command == 'train':
        result = train(args)
    else:
        result = evaluate(args)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
