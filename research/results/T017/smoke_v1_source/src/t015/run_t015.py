"""Matched-budget evidence policies with complete, resumable per-sample traces."""
from __future__ import annotations

import argparse
import base64
import fcntl
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import tempfile
import threading
import time

import fitz
import httpx
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.t015.controllers import build_prompt, parse_decision

ARM_MAP = {'fixed': ('F0', 'F1'), 'operator': ('O0', 'O1'),
           'generic': (None, 'G1'), 'claims': (None, 'C1')}


def stable_id(index):
    return f'mmlb-{index:04d}'


def select_samples(samples, n, seed):
    groups = {'NA': [], 'single_or_no_evidence': [], 'multi': []}
    for index, sample in enumerate(samples):
        group = ('NA' if sample.get('answer') == 'Not answerable' else
                 'multi' if len(sample.get('evidence_pages', [])) >= 2 else 'single_or_no_evidence')
        groups[group].append(index)
    if n >= len(samples):
        chosen = list(range(len(samples)))
    else:
        rng = random.Random(seed)
        chosen = []
        # Proportional quotas; randomize independently within each GT stratum.
        quotas = {g: int(n*len(ids)/len(samples)) for g, ids in groups.items()}
        remainder = n - sum(quotas.values())
        order = sorted(groups, key=lambda g: n*len(groups[g])/len(samples)-quotas[g], reverse=True)
        for g in order[:remainder]:
            quotas[g] += 1
        for group, ids in groups.items():
            chosen.extend(rng.sample(ids, quotas[group]))
    chosen.sort()
    memberships = {i: g for g, ids in groups.items() for i in ids}
    return chosen, memberships


def parse_answer(raw):
    clean = re.sub(r'<think\b[^>]*>.*?</think\s*>', '', raw or '', flags=re.S|re.I).strip()
    matches = list(re.finditer(r'<(answer|not_answerable|query_update)\b[^>]*>(.*?)</\1\s*>',
                              clean, flags=re.S|re.I))
    if matches:
        match = matches[-1]
        kind, answer = match.group(1).lower(), match.group(2).strip()
        if kind == 'not_answerable':
            return 'Not answerable', kind, True
        if kind == 'answer' and answer:
            if re.fullmatch(r'not answerable[.!]?', answer, re.I):
                return 'Not answerable', 'not_answerable', True
            return answer, kind, True
        return clean, kind, False
    if re.fullmatch(r'not answerable[.!]?', clean, re.I):
        return 'Not answerable', 'not_answerable', True
    return clean, 'unparsed', False


@lru_cache(maxsize=200)
def page_count(filename):
    with fitz.open(filename) as doc:
        return doc.page_count


def images_for_pages(doc_id, pages, documents, cache):
    ordered = sorted(set(pages))
    filename = str(documents/doc_id)
    count = page_count(filename)
    if any(p < 1 or p > count for p in ordered):
        raise ValueError('Out-of-range page reached renderer')
    directory = cache/Path(doc_id).stem
    directory.mkdir(parents=True, exist_ok=True)
    images, hashes = [], []
    for page in ordered:
        dest = directory/f'page_{page:04d}.png'
        if dest.exists():
            data = dest.read_bytes()
        else:
            with fitz.open(filename) as doc:
                data = doc.load_page(page-1).get_pixmap(dpi=150).tobytes('png')
            with tempfile.NamedTemporaryFile(dir=directory, suffix='.tmp', delete=False) as handle:
                handle.write(data)
                temporary = handle.name
            os.replace(temporary, dest)
        images.append(base64.b64encode(data).decode())
        hashes.append({'page': page, 'sha256': hashlib.sha256(data).hexdigest()})
    return ordered, images, hashes


def call_model(client, model, content, stage, max_tokens, pages=None, image_hashes=None, cache_dir=None):
    started = time.time()
    prompt = content if isinstance(content, str) else content[0]['text']
    seed = int(hashlib.sha256(json.dumps([stage, prompt, pages], ensure_ascii=False).encode()).hexdigest()[:8], 16)
    if cache_dir is not None:
        # Common reader inputs must produce the same recorded observation across
        # policies; a fixed SDK seed alone does not ensure this under GPU batching.
        payload = [model, stage, prompt, pages, image_hashes, max_tokens, seed, 'thinking_false_T0.1_top_p0.001_rep1.05']
        key = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_file = cache_dir/f'{key}.json'
        with (cache_dir/f'{key}.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if cache_file.exists():
                saved = json.loads(cache_file.read_text())
                record = dict(saved['record'], cache_reused=True, physical_request=False,
                              cache_key=key, cache_wait_seconds=round(time.time()-started, 4))
                return saved['raw'], record
            raw, record = call_model(client, model, content, stage, max_tokens, pages, image_hashes)
            temporary_cache = cache_file.with_suffix(f'.{os.getpid()}.tmp')
            temporary_cache.write_text(json.dumps({'raw':raw, 'record':record}, ensure_ascii=False)+'\n')
            os.replace(temporary_cache, cache_file)
            record.update(cache_reused=False, physical_request=True, cache_key=key)
            return raw, record
    response = client.chat.completions.create(
        model=model, messages=[{'role': 'user', 'content': content}], max_tokens=max_tokens,
        temperature=0.1, top_p=0.001, seed=seed,
        extra_body={'repetition_penalty': 1.05, 'chat_template_kwargs': {'enable_thinking': False}},
    )
    choice = response.choices[0]
    raw = choice.message.content or ''
    record = dict(stage=stage, raw=raw, prompt=prompt, finish_reason=choice.finish_reason,
                  usage=response.usage.model_dump() if response.usage else None,
                  seconds=round(time.time()-started, 4), pages=list(pages or []),
                  image_mapping=list(image_hashes or []), seed=seed, physical_request=True)
    if getattr(choice.message, 'reasoning_content', None):
        record['reasoning_content'] = choice.message.reasoning_content
    return raw, record


def read_jsonl(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def validate_decision(decision, visited, remaining, budget_left):
    cited = {row['page'] for row in decision['current_support']}
    if not cited.issubset(set(visited)):
        decision['parser_notes'].append('unvisited_support_citation')
        decision['parser_status'] = 'repaired'
        decision['current_support'] = [r for r in decision['current_support'] if r['page'] in visited]
        if decision['action'] == 'answer':
            can_search = bool(remaining and budget_left > 0)
            decision['action'] = 'search' if can_search else 'abstain'
            decision['next_pages'] = remaining[:min(2, budget_left)] if can_search else []
            decision['coverage_complete'] = False
            decision['uncertainty_reason'] = 'unverified_support'
    return decision


def generate_one(args, client, sample, sample_id, policy, candidates, summaries, qa_template):
    started = time.time()
    count = page_count(str(args.documents/sample['doc_id']))
    valid = list(dict.fromkeys(int(p) for p in candidates if str(p).isdigit() and 1 <= int(p) <= count))[:30]
    if not valid:
        raise ValueError(f'No valid candidates: {sample_id}')
    inspected, rounds, calls = valid[:5], [], []
    previous, selected = None, None
    controller_policy = 'generic' if policy == 'fixed' else policy
    for round_no in range(1, 4):
        pages, images, hashes = images_for_pages(sample['doc_id'], inspected, args.documents, args.pagecache)
        prompt = qa_template.format(QUESTION=sample['question'], DOCUMENT_SUMMARY='',
                                    RETRIEVED_PAGE_NUMBERS=', '.join(map(str, pages)), PAGE_TEXT='')
        prompt += ('\n\nPage citation rule: cite the PDF PAGE identifiers attached to each image below. '
                   'Printed page numbers inside images may differ; always use the attached PDF PAGE ID.\n')
        prompt += ('An external controller handles further retrieval. Your role in this call is only to '
                   'answer from the supplied pages. Keep any scratchpad brief and finish with exactly '
                   'one complete <answer>...</answer> or <not_answerable>...</not_answerable> block. '
                   'If more evidence is needed, use <not_answerable>Insufficient evidence in the supplied '
                   'pages.</not_answerable>. Do not issue a query_update or a tool request.\n')
        content = [{'type': 'text', 'text': prompt}]
        for page, img in zip(pages, images):
            content.extend([
                {'type': 'text', 'text': f'PDF PAGE {page} (use this ID for citations):'},
                {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,'+img, 'detail': 'high'}},
            ])
        qa_raw, qa_call = call_model(client, args.model, content, 'qa', args.qa_tokens, pages, hashes,
                                     cache_dir=args.qa_cache)
        qa_answer, qa_type, qa_valid = parse_answer(qa_raw)
        qa_call['parse_valid'] = qa_valid
        calls.append(qa_call)
        remaining = [p for p in valid if p not in inspected]
        remaining_rows = [(p, summaries.get(str(p), {}).get('summary', '')
                           if isinstance(summaries.get(str(p), {}), dict) else str(summaries.get(str(p), '')))
                          for p in remaining]
        control_prompt = build_prompt(controller_policy, sample['question'], qa_raw, pages,
                                      remaining_rows, 9-len(pages), round_no,
                                      max_new_pages=2, previous_state=previous)
        control_raw, control_call = call_model(client, args.model, control_prompt, 'controller', args.control_tokens)
        decision = parse_decision(control_raw, remaining, 9-len(pages), max_new_pages=2)
        decision = validate_decision(decision, pages, remaining, 9-len(pages))
        control_call['parse_valid'] = decision['parser_status'] == 'ok'
        control_call['parser_status'] = decision['parser_status']
        calls.append(control_call)
        state = dict(round=round_no, pages=list(pages), qa_answer=qa_answer, qa_type=qa_type,
                     qa_parse_valid=qa_valid, decision=decision, qa=qa_call, controller=control_call)
        rounds.append(state)
        if policy != 'fixed' and selected is None and decision['action'] in ('answer', 'abstain'):
            selected = round_no-1
        previous = decision
        if round_no < 3:
            proposed = decision['next_pages'] if policy != 'fixed' else []
            added = list(dict.fromkeys(p for p in proposed if p in remaining))[:2]
            added += [p for p in remaining if p not in added][:2-len(added)]
            inspected = list(inspected) + added
    if selected is None or policy == 'fixed':
        selected = len(rounds)-1
    endpoint = rounds[selected]
    # The selected answer and consolidation see only the selected prefix; later
    # matched-budget observations are retained solely for diagnostics.
    forced_abstain = policy != 'fixed' and endpoint['decision']['action'] == 'abstain'
    answer0 = 'Not answerable' if forced_abstain else endpoint['qa_answer']
    consolidation_prompt = (
        'Extract a concise final answer from the following document-QA response. '
        'Use only information explicitly present in that response. Do not add facts or solve '
        'missing evidence with outside knowledge. Preserve uncertainty. If the response says '
        'the evidence cannot determine the answer, output Not answerable. '
        'Return exactly <answer>your final answer</answer>.\n\n'
        f'Question: {sample["question"]}\n\nDocument-QA response:\n{endpoint["qa"]["raw"]}'
    )
    cons_raw, cons_call = call_model(client, args.model, consolidation_prompt, 'consolidation', 400)
    normalized, cons_type, cons_valid = parse_answer(cons_raw)
    cons_call['parse_valid'] = cons_valid
    answer1 = 'Not answerable' if forced_abstain else normalized
    calls.append(cons_call)
    return dict(sample_id=sample_id, doc_id=sample['doc_id'], question=sample['question'],
                evidence_pages=sample['evidence_pages'], input=sample, policy=policy, rounds=rounds,
                selected_round=selected+1, forced_abstain=forced_abstain,
                uncertainty_reason=endpoint['decision']['uncertainty_reason'],
                final_answer_off=answer0, final_answer_on=answer1,
                last_round_answer=rounds[-1]['qa_answer'], consolidation_parse_valid=cons_valid,
                final_parse_valid_off=endpoint['qa_parse_valid'] or forced_abstain,
                final_parse_valid_on=cons_valid or forced_abstain,
                calls=calls, pages_used=endpoint['pages'], collected_pages=rounds[-1]['pages'],
                seconds=round(time.time()-started, 3), error=None)


def predictions_from_trace(trace, trace_file):
    arm0, arm1 = ARM_MAP[trace['policy']]
    out = []
    for arm, consolidation in ((arm0, False), (arm1, True)):
        if arm is None:
            continue
        calls = trace.get('calls') or []
        if not consolidation:
            calls = [c for c in calls if c['stage'] != 'consolidation']
        result = {k: trace.get(k) for k in ('sample_id', 'doc_id', 'question', 'evidence_pages',
                  'input', 'policy', 'selected_round', 'forced_abstain', 'uncertainty_reason',
                  'pages_used', 'collected_pages', 'error', 'calls_incomplete')}
        result.update(arm=arm, consolidation=consolidation,
                      final_answer=trace.get('final_answer_on' if consolidation else 'final_answer_off', ''),
                      parse_valid=trace.get('final_parse_valid_on' if consolidation else 'final_parse_valid_off', False),
                      trace_file=str(trace_file),
                      calls=[{k:v for k,v in c.items() if k not in ('raw','prompt','image_mapping','reasoning_content')}
                             for c in calls])
        out.append((arm, result))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--policy', choices=list(ARM_MAP), required=True)
    parser.add_argument('--results-dir', type=Path, default=ROOT/'research/results/T015')
    parser.add_argument('--samples', type=Path, default=ROOT/'data/MMLongBench/samples.json')
    parser.add_argument('--documents', type=Path, default=ROOT/'data/MMLongBench/documents')
    parser.add_argument('--top-pages', type=Path, default=ROOT/'data/MMLongBench/query_top_pages/top_pages_k30_full.json')
    parser.add_argument('--summaries', type=Path, default=Path('/home/yzx/doct/artifacts/mmlb/qwen35_9b/summaries'))
    parser.add_argument('--pagecache', type=Path, default=Path('/home/yzx/doct/artifacts/pagecache/dpi150'))
    parser.add_argument('--qa-cache', type=Path, default=Path('/home/yzx/doct/artifacts/t015_common_qa_cache'))
    parser.add_argument('--n-samples', type=int, default=240)
    parser.add_argument('--seed', type=int, default=20261016)
    parser.add_argument('--workers', type=int, default=12)
    parser.add_argument('--base-url', default='http://127.0.0.1:8030/v1')
    parser.add_argument('--base-urls', nargs='+', help='Optional local servers, balanced by original sample index')
    parser.add_argument('--model', default='docmemo-model')
    parser.add_argument('--qa-tokens', type=int, default=2048)
    parser.add_argument('--control-tokens', type=int, default=1500)
    args = parser.parse_args()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    samples = json.loads(args.samples.read_text())
    selected, memberships = select_samples(samples, args.n_samples, args.seed)
    manifest = dict(n_samples=len(selected), seed=args.seed, selected_sample_ids=[stable_id(i) for i in selected],
                    selection='proportional NA/single-or-no-evidence/multi stratification without replacement',
                    strata={g:sum(memberships[i]==g for i in selected) for g in set(memberships.values())},
                    sample_id_to_index={stable_id(i):i for i in selected},
                    budget=dict(qa_rounds=3, controller_calls=3, page_schedule=[5,7,9],
                                max_candidates=30, consolidation_on_calls=1),
                    thinking=False, document_summary='', page_text='',
                    reader_output_schema='complete answer or not_answerable; external controller handles retrieval',
                    common_reader_observations='identical QA inputs reuse one recorded prediction across policies',
                    controller_isolation='no answer labels or GT evidence supplied to any inference call')
    manifest_path = args.results_dir/'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError('Existing manifest differs: use another results directory for another population')
    temporary_manifest = manifest_path.with_suffix(f'.{os.getpid()}.tmp')
    temporary_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    os.replace(temporary_manifest, manifest_path)
    cache = json.loads(args.top_pages.read_text())['entries']
    by_dq = {(v['doc_id'], ' '.join(v['question'].split())):v for v in cache.values()}
    summary_cache = {}
    for i in selected:
        doc_id = samples[i]['doc_id']
        if doc_id not in summary_cache:
            summary_cache[doc_id] = json.loads((args.summaries/f'{doc_id}.json').read_text()).get('pages', {})
    template = (ROOT/'prompts/doc_qa_prompt.txt').read_text()
    trace_file = args.results_dir/f'{args.policy}_traces.jsonl'
    previous = read_jsonl(trace_file)
    done = {r['sample_id']:r for r in previous}
    if len(done) != len(previous):
        raise ValueError('Duplicate trace sample IDs')
    arm_handles, arm_done = {}, {}
    for arm in ARM_MAP[args.policy]:
        if arm:
            path = args.results_dir/f'{arm}_predictions.jsonl'
            old = read_jsonl(path)
            arm_done[arm] = {r['sample_id'] for r in old}
            if len(arm_done[arm]) != len(old):
                raise ValueError('Duplicate prediction sample IDs')
            arm_handles[arm] = path.open('a')
    def write_predictions(trace):
        for arm, row in predictions_from_trace(trace, trace_file):
            if row['sample_id'] not in arm_done[arm]:
                arm_handles[arm].write(json.dumps(row, ensure_ascii=False)+'\n')
                arm_handles[arm].flush()
                arm_done[arm].add(row['sample_id'])
    for trace in previous:
        write_predictions(trace)
    clients = [OpenAI(api_key='EMPTY', base_url=url, timeout=1200, max_retries=2,
                      http_client=httpx.Client(trust_env=False))
               for url in (args.base_urls or [args.base_url])]
    todo = [i for i in selected if stable_id(i) not in done]
    print(json.dumps(dict(event='start', policy=args.policy, n=len(selected), pending=len(todo))), flush=True)
    started = time.time()
    def work(index):
        sample, sid = samples[index], stable_id(index)
        try:
            entry = by_dq[(sample['doc_id'], ' '.join(sample['question'].split()))]
            return generate_one(args, clients[index % len(clients)], sample, sid, args.policy, entry['top_pages'],
                                summary_cache[sample['doc_id']], template)
        except Exception as exc:
            return dict(sample_id=sid, doc_id=sample['doc_id'], question=sample['question'],
                        evidence_pages=sample['evidence_pages'], input=sample, policy=args.policy,
                        error=f'{type(exc).__name__}: {str(exc)[:500]}', calls=[], calls_incomplete=True,
                        final_answer_off='', final_answer_on='')
    with trace_file.open('a') as handle, ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(work, i) for i in todo]
        for future in as_completed(futures):
            trace = future.result()
            handle.write(json.dumps(trace, ensure_ascii=False)+'\n')
            handle.flush()
            write_predictions(trace)
            done[trace['sample_id']] = trace
            print(json.dumps(dict(event='sample_done', policy=args.policy, sample_id=trace['sample_id'],
                                  done=len(done), n=len(selected), error=trace.get('error'),
                                  seconds=round(time.time()-started,1))), flush=True)
    for handle in arm_handles.values():
        handle.close()
    if len(done) != len(selected):
        raise SystemExit('Incomplete trajectory generation')
    print(json.dumps(dict(event='done', policy=args.policy, n=len(done),
                          errors=sum(bool(t.get('error')) for t in done.values()))), flush=True)


if __name__ == '__main__':
    main()
