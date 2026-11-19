"""Pinned InSight-doc agent with only its Ray generation transport replaced.

The author's runner, presentation/shrink policy, crop tool, tool schema, parser,
processor and cumulative response accounting remain intact. Importing this
module does not construct an LLM, access a GPU or send a model request.
"""
from __future__ import annotations

import argparse
import ast
import asyncio
from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ART = Path('/home/yzx/doct/artifacts/T063')
OFFICIAL_ROOT = Path('/home/yzx/doct/artifacts/literature/T063_audit/InSight-doc')
OFFICIAL_COMMIT = '25c630fc1f73eca54fec0b25d0c95b48edbfd822'
VERL_COMMIT = 'f8b775807f16341c1e970050624bf6b025c90cd1'
DEDUP_SOURCE = OFFICIAL_ROOT/'verl/verl/workers/rollout/vllm_rollout/vllm_async_server.py'
PROMPT_SOURCE = OFFICIAL_ROOT/'recipe/vsearch/create_parquet_dataset.py'
for _path in (ART/'deps', OFFICIAL_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))


def sha(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _official_ast_value(path: Path, name: str):
    """Read an original constant/function without importing CUDA/Ray modules."""
    tree = ast.parse(path.read_text(), filename=str(path))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            import numpy as np
            namespace = {'np': np}
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), namespace)
            return namespace[name]
    raise ValueError('Pinned author symbol not found: '+name)


def source_inventory() -> dict[str, Any]:
    head = subprocess.check_output(['git', '-C', str(OFFICIAL_ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    verl_head = subprocess.check_output(['git', '-C', str(OFFICIAL_ROOT/'verl'), 'rev-parse', 'HEAD'], text=True).strip()
    if head != OFFICIAL_COMMIT or verl_head != VERL_COMMIT:
        raise ValueError('Official checkout revision differs')
    files = sorted((OFFICIAL_ROOT/'insight_agent_core').glob('*.py')) + [
        PROMPT_SOURCE, DEDUP_SOURCE,
        OFFICIAL_ROOT/'evals/agent_configs/insight_qwen_agent_core_zoom_factor2_area3500_rescale025.yaml',
        OFFICIAL_ROOT/'evals/model_configs/release_ray_vllm.yaml',
    ]
    return dict(repository=str(OFFICIAL_ROOT), commit=head, verl_commit=verl_head,
                manifest={str(p): sha(p) for p in files},
                placeholder_dedup_source=str(DEDUP_SOURCE), placeholder_dedup_source_sha256=sha(DEDUP_SOURCE),
                transport='single-process vllm.LLM token-in/token-out; original Ray endpoint replaced')


@dataclass(frozen=True)
class RuntimeSettings:
    max_model_len: int = 131072
    response_length: int = 16384
    max_user_turns: int = 10
    max_assistant_turns: int = 11
    max_parallel_calls: int = 1
    initial_rescale: float = .25
    region_zoom_in_factor: float = 2.0
    gpt_image_max_area: int = 3500**2
    crop_image_max_area: int = 1280**2
    processor_concurrency: int = 1
    seed: int = 63019

    def __post_init__(self):
        if type(self.max_model_len) is not int or self.max_model_len <= self.response_length:
            raise ValueError('A finite model context larger than response_length is required')
        expected = dict(response_length=16384, max_user_turns=10, max_assistant_turns=11,
                        max_parallel_calls=1, initial_rescale=.25, region_zoom_in_factor=2.,
                        gpt_image_max_area=3500**2, crop_image_max_area=1280**2)
        if any(getattr(self, k) != v for k, v in expected.items()):
            raise ValueError('T063 preserves the author agent policy and response budget')


def normalize_generation_output(value):
    from insight_agent_core.runtime import CoreGenerationOutput
    if isinstance(value, CoreGenerationOutput):
        return value
    if isinstance(value, (list, tuple)):
        if len(value) != 1:
            raise ValueError('One native request output is required')
        value = value[0]
    outputs = getattr(value, 'outputs', None)
    if not isinstance(outputs, (list, tuple)) or len(outputs) != 1:
        raise ValueError('Native vLLM output must contain exactly one candidate')
    completion = outputs[0]
    log_probs = None
    if getattr(completion, 'logprobs', None):
        log_probs = [float(item[token].logprob) for token, item in zip(completion.token_ids, completion.logprobs)]
    return CoreGenerationOutput(token_ids=list(completion.token_ids), log_probs=log_probs,
                                num_preempted=getattr(value, 'num_preempted', None), metrics={})


class LocalVLLMEndpointPool:
    """The original endpoint interface, backed by one already-created LLM.

    Journal.generate is synchronous and receives actual backend token IDs plus
    source_prompt_ids before the exact author placeholder-collapse operation.
    It may return CoreGenerationOutput or the native RequestOutput(s).
    """
    def __init__(self, llm, *, journal=None, processor=None, max_model_len=131072,
                 response_length=16384, prompt_length=None):
        self.llm, self.journal, self.processor = llm, journal, processor
        self.max_model_len = max_model_len
        self.response_length = response_length
        self.prompt_length = max_model_len if prompt_length is None else prompt_length
        self.dedup = _official_ast_value(DEDUP_SOURCE, '_dedup_vllm_multimodal_placeholder_tokens')
        self.dedup_source_sha256 = sha(DEDUP_SOURCE)
        self.calls: list[dict[str, Any]] = []

    async def generate(self, *, request_id, prompt_ids, sampling_params, images=None,
                       videos=None, messages=None, tools=None):
        if self.processor is None:
            raise ValueError('Pool requires the same original processor used by the runtime')
        source_ids = list(prompt_ids)
        backend_ids = self.dedup(source_ids, self.processor)
        params = dict(sampling_params)
        # Same safety bound as the author's Ray vLLM server, evaluated on the
        # expanded processor IDs before collapsing multimodal placeholders.
        available = self.max_model_len - len(source_ids)
        if available < 0:
            raise ValueError(f'Prompt length ({len(source_ids)}) exceeds the model maximum context ({self.max_model_len})')
        if 'max_tokens' in params:
            requested = params.pop('max_tokens')
        elif 'max_new_tokens' in params:
            requested = params.pop('max_new_tokens')
        else:
            requested = self.response_length + self.prompt_length - len(source_ids)
        params['max_tokens'] = max(0, min(requested, available))
        params['logprobs'] = 0 if params.pop('logprobs', False) else None
        params.setdefault('repetition_penalty', 1.0)
        record = dict(request_id=request_id, source_prompt_ids=source_ids,
                      backend_prompt_ids=list(backend_ids), sampling_params=params,
                      placeholder_dedup_source_sha256=self.dedup_source_sha256,
                      images=len(images or []), videos=len(videos or []))
        self.calls.append(record)
        started = time.perf_counter()
        if self.journal is not None:
            output = self.journal.generate(llm=self.llm, prompt_ids=list(backend_ids),
                source_prompt_ids=source_ids, sampling_params=params, images=images, videos=videos,
                request_id=request_id, messages=messages, tools=tools)
        else:
            # Imported only after an explicitly created real LLM is supplied.
            from vllm import SamplingParams
            from vllm.inputs import TokensPrompt
            multi_modal_data = {}
            if images is not None:
                multi_modal_data['image'] = images
            if videos is not None:
                multi_modal_data['video'] = videos
            prompt = TokensPrompt(prompt_token_ids=list(backend_ids), multi_modal_data=multi_modal_data)
            output = self.llm.generate([prompt], SamplingParams(**params), use_tqdm=False)
        result = normalize_generation_output(output)
        record.update(completion_ids=list(result.token_ids), seconds=time.perf_counter()-started)
        return result


def _public_case(case):
    forbidden = {'answer', 'answers', 'evidence_pages', 'historical_scores', 'ground_truth', 'score'}
    if forbidden & set(case):
        raise ValueError('Private label fields present in generation case')
    paths = [str(Path(p).resolve(strict=True)) for p in case['image_paths']]
    expected = list(range(1, case['n_pages']+1))
    if case['selected_pages'] != expected or len(paths) != case['n_pages']:
        raise ValueError('Original full-document page ordering must be preserved')
    question = case.get('question')
    if not isinstance(question, str) or not question.strip():
        raise ValueError('Public question must be a nonempty string')
    return paths, question


def build_author_raw_prompt(case):
    paths, question = _public_case(case)
    system = _official_ast_value(PROMPT_SOURCE, 'QWEN3_VL_ANALYSIS_PROMPT')
    # Same messages as the released insight_qwen_agent parquet prompt after
    # RLHFDataset._build_messages expands its <image> placeholders.
    return [dict(role='system', content=[dict(type='text', text=system)]),
            dict(role='user', content=[dict(type='image', image=p) for p in paths]+[
                dict(type='text', text=question)])]


def image_descriptors(value):
    from PIL import Image
    if isinstance(value, Image.Image):
        out = io.BytesIO(); value.save(out, format='PNG')
        return dict(type='image_descriptor', width=value.width, height=value.height,
                    png_sha256=hashlib.sha256(out.getvalue()).hexdigest())
    if isinstance(value, dict):
        return {k: image_descriptors(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [image_descriptors(x) for x in value]
    return value


class OfficialRunner:
    def __init__(self, model_path, settings=None, endpoint_pool=None, *, tokenizer=None, processor=None):
        from transformers import AutoProcessor, AutoTokenizer
        from insight_agent_core import InSightQwenAgentConfig, InSightQwenAgentRunner, StandaloneInSightRuntime
        from insight_agent_core.config import build_tool_schemas, infer_processor_image_patch_size, load_agent_settings
        from insight_agent_core.prompt_length import TokenizedPromptLengthEstimator
        from insight_agent_core.runtime import CoreFunctionCall
        from insight_agent_core.tool_parser import ToolParser

        self.model_path = str(Path(model_path).resolve(strict=True))
        self.settings = RuntimeSettings(**settings) if isinstance(settings, dict) else settings or RuntimeSettings()
        self.source = source_inventory()
        self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(self.model_path, local_files_only=True, trust_remote_code=True)
        self.processor = processor or AutoProcessor.from_pretrained(self.model_path, local_files_only=True, trust_remote_code=True)
        if endpoint_pool is None:
            endpoint_pool = _NoGenerationPool()
        self.endpoint_pool = endpoint_pool
        if isinstance(endpoint_pool, LocalVLLMEndpointPool):
            if endpoint_pool.processor is not None and endpoint_pool.processor is not self.processor:
                raise ValueError('Generation and runtime must share the exact processor instance')
            endpoint_pool.processor = self.processor
            endpoint_pool.max_model_len = self.settings.max_model_len
            endpoint_pool.prompt_length = self.settings.max_model_len
            endpoint_pool.response_length = self.settings.response_length

        settings_file = OFFICIAL_ROOT/'evals/agent_configs/insight_qwen_agent_core_zoom_factor2_area3500_rescale025.yaml'
        agent, name = load_agent_settings(str(settings_file))
        schemas = build_tool_schemas(agent['qwen_tool_list'])
        s = self.settings
        self.config = InSightQwenAgentConfig(prompt_length=s.max_model_len, response_length=s.response_length,
            max_user_turns=s.max_user_turns, max_assistant_turns=s.max_assistant_turns,
            max_parallel_calls=s.max_parallel_calls, tool_schemas=schemas,
            tool_parser_name=agent['tool_parser'], initial_rescale=s.initial_rescale,
            gpt_image_max_area=s.gpt_image_max_area, crop_image_max_area=s.crop_image_max_area,
            initial_input_pixels_lower_bound=agent['initial_input_pixels_lower_bound'],
            region_zoom_in_factor=s.region_zoom_in_factor,
            max_tool_response_length=agent['max_tool_response_length'],
            tool_response_truncate_side=agent['tool_response_truncate_side'], agent_name=name,
            prompt_length_estimator='tokenized', prompt_length_safety_margin=0)
        parser = ToolParser.get_tool_parser(agent['tool_parser'], self.tokenizer)

        async def extract_tool_calls(ids):
            _, calls = await parser.extract_tool_calls(ids)
            return [CoreFunctionCall(name=c.name, arguments=c.arguments) for c in calls]

        self.runtime = StandaloneInSightRuntime(tokenizer=self.tokenizer, processor=self.processor,
            endpoint_pool=endpoint_pool, tool_call_extractor=extract_tool_calls,
            apply_chat_template_kwargs={'max_tool_calls': s.max_user_turns},
            processor_concurrency=s.processor_concurrency,
            image_patch_size=infer_processor_image_patch_size(self.processor),
            prompt_length_estimator=TokenizedPromptLengthEstimator())
        self.runner = InSightQwenAgentRunner(self.config, self.runtime)
        # Exact sampling values in the released ray_vllm YAML, plus the
        # explicitly frozen T063 seed used for both arms.
        from omegaconf import OmegaConf
        release_model = OmegaConf.to_container(OmegaConf.load(
            OFFICIAL_ROOT/'evals/model_configs/release_ray_vllm.yaml'), resolve=False)
        # Resolve defaults without depending on sampling environment overrides.
        sampling = release_model['ray_vllm']['sampling']
        def released_default(value):
            if isinstance(value, str) and value.startswith('${oc.env:'):
                literal = value.rsplit(',', 1)[1].removesuffix('}')
                return ast.literal_eval(literal)
            return value
        self.sampling_params = {k: released_default(v) for k, v in sampling.items()}
        self.sampling_params.update(logprobs=False, seed=s.seed)

    async def arun_case(self, case):
        raw_prompt = build_author_raw_prompt(case)
        result = await self.runner.run(dict(self.sampling_params), raw_prompt=raw_prompt,
            extra_info={'question_id': case['sample_id']}, tools_kwargs={}, validate=True,
            conversation_export_id=case['sample_id'])
        messages = result.export_payload.messages
        assistant = [m['content'] for m in messages if m.get('role') == 'assistant']
        return dict(raw_result=result,
            response_text=self.tokenizer.decode(result.response_ids, skip_special_tokens=True),
            final_response=assistant[-1] if assistant else '',
            messages=image_descriptors(messages),
            presented_image_refs=result.export_payload.presented_image_refs,
            metrics=result.metrics, extra_fields=result.extra_fields,
            export_failure_events=result.export_payload.failure_events,
            failure_reasons=result.export_payload.final_failure_reasons,
            critical_failure=result.export_payload.critical_failure,
            actual_initial_rescale=result.export_payload.actual_initial_rescale,
            settings=asdict(self.settings), source=self.source)

    def run_case(self, case):
        return asyncio.run(self.arun_case(case))

    async def acpu_encode_case(self, case):
        raw_prompt = build_author_raw_prompt(case)
        messages, originals, presented, scale, metadata = self.runner.build_presented_prompt(raw_prompt, training_mode=False)
        multi_modal = await self.runtime.process_vision_info(messages)
        images, videos, fit = await self.runner.fit_initial_prompt_to_prompt_length(
            messages, presented, multi_modal.get('images'), multi_modal.get('videos'))
        ids = await self.runtime.apply_chat_template(messages, tools=self.config.tool_schemas,
            images=images, videos=videos)
        estimate = await self.runtime.estimate_prompt_length(messages=messages, tools=self.config.tool_schemas,
            images=images, videos=videos, prompt_ids=ids)
        dedup = _official_ast_value(DEDUP_SOURCE, '_dedup_vllm_multimodal_placeholder_tokens')
        backend_ids = dedup(ids, self.processor)
        return dict(sample_id=case['sample_id'], n_pages=case['n_pages'], images=len(originals),
            full_document_order_preserved=True, source_prompt_tokens=len(ids),
            backend_prompt_tokens_before_mm_expansion=len(backend_ids),
            estimated_prompt_tokens=estimate.token_count, prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            actual_initial_rescale=scale, initial_rescale_metadata=metadata, fit=fit,
            source_prompt_has_no_private_fields=True, model_requests=0)

    def cpu_encode_case(self, case):
        return asyncio.run(self.acpu_encode_case(case))


class _NoGenerationPool:
    async def generate(self, **kwargs):
        raise RuntimeError('CPU encoding runtime cannot perform generation')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cpu-check', action='store_true', required=True)
    parser.add_argument('--model-path', required=True)
    parser.add_argument('--cases', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    runner = OfficialRunner(args.model_path)
    cases = [json.loads(line) for line in Path(args.cases).read_text().splitlines() if line.strip()]
    checks = []
    for case in cases:
        check = runner.cpu_encode_case(case)
        checks.append(check)
        print(json.dumps(check, ensure_ascii=False), flush=True)
    output = dict(status='PASS' if all(c['fit'].get('fits_prompt_length') for c in checks) else 'FAILED',
                  cases=checks, settings=asdict(runner.settings), source=runner.source,
                  model_path=runner.model_path, model_requests=0, gpu_queries=0)
    target = Path(args.output); target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(output, ensure_ascii=False, sort_keys=True, indent=2)+'\n')


if __name__ == '__main__':
    main()
