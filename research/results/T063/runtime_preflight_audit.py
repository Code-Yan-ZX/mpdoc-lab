#!/usr/bin/env python3
"""Independent T063 CPU audit, with no model construction or private labels.

Run with the prepared T057 Python. The only endpoint execution uses a synthetic
journal stub returning three integer tokens. No model/GPU/API is accessed.
"""
from __future__ import annotations

import ast
import asyncio
from collections import Counter
import hashlib
import importlib.metadata
import json
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

REPO = Path('/home/yzx/doct/mpdoc-lab')
OUT = Path(__file__).resolve().parent
ART = Path('/home/yzx/doct/artifacts/T063')
AUTHOR = Path('/home/yzx/doct/artifacts/literature/T063_audit/InSight-doc')
BASE = Path('/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def git(*args, root=AUTHOR):
    return subprocess.check_output(['git', '-C', str(root), *args], text=True).strip()


def main():
    sys.path.insert(0, str(REPO))
    from src.t063 import official_runtime as adapter
    from insight_agent_core.runtime import CoreGenerationOutput
    checks = []

    def check(name, passed, **detail):
        checks.append(dict(name=name, passed=bool(passed), **detail))
        if not passed:
            raise AssertionError(name)

    inventory = adapter.source_inventory()
    check('pinned_author_and_verl_commits',
          inventory['commit'] == adapter.OFFICIAL_COMMIT
          and inventory['verl_commit'] == adapter.VERL_COMMIT)
    check('author_tracked_checkout_unmodified', not git('diff', '--name-only', 'HEAD'))
    check('verl_tracked_checkout_unmodified',
          not git('diff', '--name-only', 'HEAD', root=AUTHOR/'verl'))

    selection = json.loads((OUT/'selection.json').read_text())
    cases = rows(ART/'public_cases.jsonl')
    source = rows(selection['source_public_path'])
    sort_key = lambda c: digest([20261119063, c['pdf_sha256'], c['sample_id']])
    expected = sorted((c for c in source if c['split'] == 'smoke'), key=sort_key)
    expected += sorted((c for c in source if c['split'] == 'formal'), key=sort_key)[:12]
    check('selection_recomputed_from_public_only',
          [c['sample_id'] for c in cases] == [c['sample_id'] for c in expected],
          counts=dict(Counter(c['split'] for c in cases)), seed=20261119063)
    check('unique_14_documents', len(cases) == len({c['pdf_sha256'] for c in cases}) == 14)
    source_by_id = {c['sample_id']: c for c in source}
    forbidden = {'answer', 'answers', 'evidence_pages', 'historical_scores',
                 'ground_truth', 'score', 'reference', 'reference_answer', 'truth'}
    forbidden_hits = []
    def scan_keys(value, trail=''):
        if isinstance(value, dict):
            for k, v in value.items():
                if k.casefold() in forbidden:
                    forbidden_hits.append(trail+'/'+k)
                scan_keys(v, trail+'/'+k)
        elif isinstance(value, list):
            for i, v in enumerate(value):
                scan_keys(v, trail+'/'+str(i))
    for case in cases:
        scan_keys(case, case['sample_id'])
    check('public_cases_no_private_label_keys_recursively', not forbidden_hits,
          keys_checked=sorted(forbidden), private_truth_opened=False)
    changed = [p for p, expected_sha in selection['public_manifest'].items() if sha(p) != expected_sha]
    check('all_public_manifest_hashes_verified', not changed,
          files=len(selection['public_manifest']), private_manifest_read=False)

    page_checks = []
    for case in cases:
        src = source_by_id[case['sample_id']]
        check('public_case_identity_'+case['sample_id'],
              all(case[k] == src[k] for k in
                  ('sample_id', 'split', 'doc_id', 'question', 'n_pages', 'pdf_sha256'))
              and case['source_public_case_sha256'] == digest(src))
        raw = adapter.build_author_raw_prompt(case)
        system = adapter._official_ast_value(adapter.PROMPT_SOURCE, 'QWEN3_VL_ANALYSIS_PROMPT')
        check('author_raw_prompt_'+case['sample_id'],
              raw[0] == {'role':'system','content':[{'type':'text','text':system}]}
              and raw[1] == {'role':'user','content':[
                  *[{'type':'image','image':str(Path(p).resolve(strict=True))}
                    for p in case['image_paths']], {'type':'text','text':case['question']}]})
        # Exact make_map_fn(<image>*N+question) expansion by RLHFDataset._build_messages
        # yields this ordered image list and one original question text segment.
        ok = (case['selected_pages'] == list(range(1, case['n_pages']+1))
              and case['rendered_pages'] == case['n_pages']
              and case['preparation_status'] == 'complete'
              and not case['render_errors'] and not case['replacement_allowed'])
        for index, page in enumerate(case['pages'], 1):
            path = Path(page['path'])
            with path.open('rb') as f:
                header = f.read(24)
            dims = struct.unpack('>II', header[16:24])
            ok &= (header[:8] == b'\x89PNG\r\n\x1a\n'
                   and dims == (page['width'], page['height'])
                   and page['page'] == index and page['dpi'] == 200
                   and page['render_status'] == 'complete'
                   and case['image_paths'][index-1] == page['path'])
        page_checks.append({'sample_id':case['sample_id'],'pages':case['n_pages'],
                            'passed':bool(ok)})
    check('all_494_pages_order_dimensions_dpi_and_no_replacement',
          sum(c['n_pages'] for c in cases) == 494 and all(p['passed'] for p in page_checks),
          cases=page_checks, total_pages=494, source_render_dpi=200)

    invalid = dict(cases[0], answer='FORBIDDEN_SENTINEL')
    try:
        adapter.build_author_raw_prompt(invalid)
    except ValueError:
        rejected = True
    else:
        rejected = False
    check('adapter_rejects_label_bearing_case', rejected)
    invalid = dict(cases[0], selected_pages=[1])
    try:
        adapter.build_author_raw_prompt(invalid)
    except ValueError:
        rejected = True
    else:
        rejected = False
    check('adapter_rejects_page_subset', rejected)

    defaults = adapter.RuntimeSettings()
    check('author_policy_defaults', defaults.response_length == 16384
          and defaults.max_user_turns == 10 and defaults.max_assistant_turns == 11
          and defaults.max_parallel_calls == 1 and defaults.initial_rescale == .25
          and defaults.region_zoom_in_factor == 2
          and defaults.gpt_image_max_area == 3500**2
          and defaults.crop_image_max_area == 1280**2)
    for key, value in [('response_length', 1024), ('initial_rescale', .5),
                       ('max_parallel_calls', 2), ('region_zoom_in_factor', 1)]:
        try:
            adapter.RuntimeSettings(**{key:value})
        except ValueError:
            rejected = True
        else:
            rejected = False
        check('rejects_policy_change_'+key, rejected)

    # This exercises the adapter transport itself without vLLM or a model.
    processor_type = type('Qwen3VLImageProcessorCPUStub', (), {})
    processor = SimpleNamespace(image_processor=processor_type(), image_token_id=9, video_token_id=8)
    class StubJournal:
        def generate(self, **kwargs):
            self.payload = kwargs
            return CoreGenerationOutput(token_ids=[101, 102, 103])
    journal = StubJournal()
    pool = adapter.LocalVLLMEndpointPool(None, journal=journal, processor=processor)
    source_ids = [1, 9, 9, 9, 2, 3, 9, 9, 2]
    images = [object(), object()]
    sampling = dict(max_tokens=17, temperature=.7, top_p=.8, top_k=20,
                    presence_penalty=1.5, repetition_penalty=1., seed=63019,
                    logprobs=False)
    messages, tools = [{'role':'user','content':'CPU_STUB'}], [{'name':'image_zoom_in_tool'}]
    output = asyncio.run(pool.generate(request_id='audit-stub-only', prompt_ids=source_ids,
        sampling_params=sampling, images=images, videos=None, messages=messages, tools=tools))
    sent = journal.payload
    check('author_placeholder_dedup_before_backend',
          sent['prompt_ids'] == [1,9,2,3,9,2]
          and sent['source_prompt_ids'] == source_ids
          and source_ids == [1,9,9,9,2,3,9,9,2])
    check('transport_retains_image_message_tool_identity',
          sent['images'] is images and sent['messages'] is messages and sent['tools'] is tools)
    check('transport_retains_sampling_and_native_token_ids',
          output.token_ids == [101,102,103]
          and sent['sampling_params'] == {**sampling,'logprobs':None}
          and sampling['logprobs'] is False)
    check('normalizer_uses_native_token_ids',
          adapter.normalize_generation_output(SimpleNamespace(outputs=[SimpleNamespace(
              token_ids=[44,55],logprobs=None)],num_preempted=0)).token_ids == [44,55])

    # Inspect dataflow only: no private file is opened; imports have no LLM side effects.
    adapter_tree = ast.parse((REPO/'src/t063/official_runtime.py').read_text())
    gen_names = {n.id for n in ast.walk(adapter_tree) if isinstance(n, ast.Name)}
    check('runtime_has_no_truth_or_judge_dependency',
          not ({'SOURCE_TRUTH','truth_path','judge','private_manifest'} & gen_names))
    encoding_path = ART/'author_encoding_check_base.json'
    encoding = json.loads(encoding_path.read_text())
    encoding_by_id = {c['sample_id']:c for c in encoding['cases']}
    check('reviewed_all14_author_cpu_encoding_receipt',
          encoding['status']=='PASS' and encoding['model_requests']==0
          and encoding['gpu_queries']==0
          and set(encoding_by_id)=={c['sample_id'] for c in cases}
          and all(encoding_by_id[c['sample_id']]['images']==c['n_pages']
                  and encoding_by_id[c['sample_id']]['full_document_order_preserved']
                  and encoding_by_id[c['sample_id']]['fit']['fits_prompt_length']
                  and encoding_by_id[c['sample_id']]['fit']['prompt_shrink_count']==0
                  and encoding_by_id[c['sample_id']]['actual_initial_rescale']==.25
                  for c in cases),
          provenance='Produced by preflight_review; independently read and identity/metadata checked here, not re-encoded.',
          path=str(encoding_path),sha256=sha(encoding_path),
          prompt_tokens_min=min(c['source_prompt_tokens'] for c in encoding['cases']),
          prompt_tokens_max=max(c['source_prompt_tokens'] for c in encoding['cases']),
          extra_initial_shrink_count=0)
    check('encoding_receipt_uses_pinned_unmodified_source',
          encoding['source']['commit']==inventory['commit']
          and encoding['source']['verl_commit']==inventory['verl_commit']
          and encoding['source']['manifest']==inventory['manifest'])
    transport_path=ART/'author_cpu_transport_check.json'
    transport=json.loads(transport_path.read_text())
    check('reviewed_author_cpu_two_turn_tool_receipt',
          transport['status']=='PASS' and transport['real_model_calls']==0
          and transport['gpu_queries']==0 and transport['scripted_outputs_only']
          and len(transport['calls'])==2
          and [c['images'] for c in transport['calls']]==[1,2]
          and transport['calls'][0]['max_tokens']==16384
          and 0<transport['calls'][1]['max_tokens']<16384
          and [r['kind'] for r in transport['author_crop_refs']]==['initial','region_crop']
          and transport['source']['manifest']==inventory['manifest'],
          provenance='Produced by preflight_review; independently read here; synthetic scripted completions, not model quality.',
          path=str(transport_path),sha256=sha(transport_path),
          max_tokens=[c['max_tokens'] for c in transport['calls']])
    packages = {}
    for name in ['torch','vllm','transformers','Pillow','omegaconf','ray','qwen-vl-utils']:
        try:
            dist = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
        else:
            packages[name] = {'version':dist.version,'location':str(dist.locate_file(''))}

    source_paths = [REPO/'src/t063/official_runtime.py', REPO/'src/t063/journal.py',
                    REPO/'src/t063/prepare.py', REPO/'src/t063/common.py',
                    AUTHOR/'verl/verl/utils/dataset/rl_dataset.py',
                    AUTHOR/'recipe/vsearch/create_parquet_dataset.py',
                    AUTHOR/'README.md', AUTHOR/'pyproject.toml']
    result = dict(schema=1, experiment='T063', type='independent_runtime_cpu_preflight',
        passed=all(c['passed'] for c in checks), checks=checks,
        script_sha256=sha(__file__), source_sha256={str(p):sha(p) for p in source_paths},
        author_source=inventory, python=sys.version, packages=packages,
        model_constructions=0, model_requests=0, gpu_actions=0,
        synthetic_transport_requests=1, private_truth_opened=False,
        static_review={
            'prompt':'Matches original make_map_fn insight_qwen_agent image-placeholder expansion and RLHFDataset._build_messages semantics; same source system string and unchanged question, all physical pages in order.',
            'controller':'InSightQwenAgentRunner, StandaloneInSightRuntime, Hermes parser and schema registry are imported directly from pinned unmodified official checkout.',
            'images':'Author build_presented_prompt owns .25 initial rescale and context-triggered shrink. Source pages remain 200dpi originals. Author crop tool transforms presented coordinates to high-resolution original coordinates; original and nested pixel contracts independently tested in author_core_cpu_audit.json.',
            'budget':'Author handle_generating_state clamps new tokens by cumulative response_mask and expanded source-prompt context, not collapsed backend length. Author handle_processing_tools_state adds mask-0 tool suffixes to this same aggregate. Limits 10 user/11 assistant turns, one parallel tool, 16384 aggregate response tokens retained.',
            'transport':'Only Ray endpoint replaced with native single-process vLLM token-in/token-out. Original VERL multimodal-placeholder collapse is extracted verbatim by AST. Both pre-collapse and actual backend IDs are recorded; generated native IDs are passed back without text retokenization.',
            'native_expansion_contract':'Journal requires native output.prompt_token_ids to exactly equal expanded source_prompt_ids. A mismatch is saved as a received response with known usage and backend_expanded_prompt_matches_source=false, then rejected before controller continuation; it cannot automatically replay. Synthetic match/mismatch paths are exercised in journal_cpu_audit.json; real backend equivalence must still pass GPU smoke.',
            'ledger':'Journal writes durable start before llm.generate; failed/unknown requests consume the physical cap, have unknown_usage=true and cannot automatically retry/replay. Each native completion has lossless request/images/response token records. journal_cpu_audit.json independently exercises the actual Journal and gate with CPU backend stubs.',
            'labels':'Preparation selects and renders public-only cohort before truth copy. Runtime arun_case passes only question_id as extra_info. No judge/truth reader appears in adapter. No private truth contents were opened by this audit.',
            'execution_overlay':'Study success requires nonempty last assistant content, no critical_failure/response_truncated and no literal tool_call marker. A known failure is scored zero independently of semantic QA correctness; unknown execution retains null. This conservative overlay differs from direct author-paper answer evaluation and must be counted separately.',
        },
        limitations=[
            'This is CPU source/transport/data-contract verification. Actual vLLM multimodal generation and checkpoint quality are not established by a synthetic stub.',
            'T063 local context is 131072; released Ray YAML default is 262144. Any triggered author shrink or context exhaustion must be reported for each arm.',
            'Current environment versions differ from README tested Python3.12/torch2.9.1/vLLM0.14.0rc2/transformers4.57.6. Successful CPU encoding does not establish GPU kernel/runtime compatibility.',
            'Small historical development cohort and a different standing evaluator do not reproduce the original paper benchmark or support a SOTA claim.',
            'This compares released InSight-doc8B with its Qwen3VL8B base under one author policy, not the older Qwen3.5-9B backbone.',
            'All14 public-case encoding and two-turn scripted-tool receipts were independently read and identities/source hashes checked; full-document encoding was not duplicated in this audit.',
        ])
    path = OUT/'runtime_preflight_audit.json'
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(json.dumps({'path':str(path),'passed':result['passed'],'checks':len(checks),
        'public_pages':494,'manifest_files':len(selection['public_manifest']),
        'model_requests':0,'gpu_actions':0}, ensure_ascii=False))


if __name__ == '__main__':
    main()
