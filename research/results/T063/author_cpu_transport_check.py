"""Reproducible CPU-only author tool loop; scripted tokens, no model requests."""
from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from src.t063.official_runtime import OfficialRunner, LocalVLLMEndpointPool, RuntimeSettings
from insight_agent_core.runtime import CoreGenerationOutput

ART = Path('/home/yzx/doct/artifacts/T063')
BASE = Path('/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct')


class ScriptedJournal:
    def __init__(self):
        self.calls = []
        self.tokenizer = None
        self.script = [
            '<tool_call>{"name":"image_zoom_in_tool","arguments":{"img_idx":0,"label":"CPU coordinate evidence","bbox_2d":[250,250,750,750]}}</tool_call>',
            '<answer>CPU_TEST_ONLY</answer>',
        ]

    def generate(self, *, llm, prompt_ids, source_prompt_ids, sampling_params,
                 images, videos, request_id, messages, tools):
        if llm is not None:
            raise AssertionError('This check must never receive a real LLM')
        turn = len(self.calls)
        if turn >= len(self.script):
            raise AssertionError('Unexpected third generation')
        self.calls.append(dict(source_tokens=len(source_prompt_ids),
            backend_tokens=len(prompt_ids), images=len(images or []),
            max_tokens=sampling_params['max_tokens']))
        return CoreGenerationOutput(token_ids=self.tokenizer.encode(self.script[turn], add_special_tokens=False))


class BoundaryJournal:
    def __init__(self):
        self.params = []

    def generate(self, **kwargs):
        self.params.append(kwargs['sampling_params'])
        return CoreGenerationOutput(token_ids=[17])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-path', default=str(BASE))
    parser.add_argument('--cases', default=str(ART/'public_cases.jsonl'))
    parser.add_argument('--output', default=str(ART/'author_cpu_transport_check.json'))
    args = parser.parse_args()
    public = json.loads(Path(args.cases).read_text().splitlines()[0])
    case = dict(sample_id='CPU_TEST_ONLY', n_pages=1, selected_pages=[1],
                image_paths=public['image_paths'][:1], question='CPU transport test only')
    journal = ScriptedJournal()
    pool = LocalVLLMEndpointPool(None, journal=journal)
    runner = OfficialRunner(args.model_path, RuntimeSettings(), pool)
    journal.tokenizer = runner.tokenizer
    result = runner.run_case(case)
    assert result['final_response'] == '<answer>CPU_TEST_ONLY</answer>'
    assert not result['critical_failure']
    assert len(journal.calls) == 2
    assert [x['images'] for x in journal.calls] == [1, 2]
    assert journal.calls[0]['max_tokens'] == 16384
    assert journal.calls[1]['max_tokens'] < 16384
    assert all(c['source_tokens'] > c['backend_tokens'] for c in journal.calls)
    refs = result['presented_image_refs']
    assert len(refs) == 2 and refs[1]['kind'] == 'region_crop'
    assert refs[1]['source_original_img_idx'] == 0

    boundary_journal = BoundaryJournal()
    boundary_pool = LocalVLLMEndpointPool(None, journal=boundary_journal,
        processor=runner.processor, max_model_len=800)
    async def boundary_checks():
        await boundary_pool.generate(request_id='CPU_CLAMP', prompt_ids=[17]*795,
                                     sampling_params={'max_tokens': 50})
        await boundary_pool.generate(request_id='CPU_ALIAS', prompt_ids=[17]*795,
                                     sampling_params={'max_new_tokens': 50})
        rejected = False
        try:
            await boundary_pool.generate(request_id='CPU_OVERSIZE', prompt_ids=[17]*801,
                                         sampling_params={'max_tokens': 50})
        except ValueError:
            rejected = True
        assert rejected and len(boundary_journal.params) == 2
        assert all(p['max_tokens'] == 5 for p in boundary_journal.params)
        return dict(expanded_prompt_tokens=795, max_model_len=800,
                    requested_new_tokens=50, actual_max_tokens=5,
                    oversized_rejected_before_transport=rejected,
                    max_new_tokens_alias_preserved=True)
    boundary = asyncio.run(boundary_checks())
    receipt = dict(status='PASS', scripted_outputs_only=True, real_model_calls=0,
        gpu_queries=0, parser='original Hermes', calls=journal.calls,
        author_crop_refs=refs, final_response=result['final_response'],
        author_context_safety=boundary, source=result['source'])
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2)+'\n')
    print(json.dumps(dict(status='PASS', output=str(path), calls=journal.calls,
                         author_context_safety=boundary), ensure_ascii=False))


if __name__ == '__main__':
    main()
