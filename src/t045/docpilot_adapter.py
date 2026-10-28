"""T045 CPU adapter for the author's DocPilot ReAct agent (no calls on import).

This is a same-backbone port, not a reproduction of the paper's full system:
all online calls, including Analyze's self-verifier, use Qwen3.5-9B; existing
DocLens MinerU 2.5 page assets replace the author's newer MinerU output. The
author's prompts and tool implementations are unchanged. SDK/request retries
are disabled; the author's tool-level image-compression recovery is retained.

``inspect_assets(path)`` is offline. ``await run(sample, config, recorder)``
must run in a dedicated sequential worker to avoid upstream app/utils import
collisions. The parent recorder owns every HTTP request, wire persistence,
normalization and call budget; this module creates no HTTP client. It never
passes gold answers to the agent or evaluates answers. Fatal recorder failures
must derive directly from BaseException, so upstream recovery cannot hide them.
"""

from __future__ import annotations

import asyncio
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any


UPSTREAM_DIR = Path('/home/yzx/doct/artifacts/T045/upstream/DocPilot')
UPSTREAM_COMMIT = '5d9865fc314e5df341a13481416a635ee6f186c4'
MODEL = 'Qwen3.5-9B'
DEFAULT_ASSETS = Path('/home/yzx/doct/artifacts/DocLens/data/MMLongBenchDoc/documents')
_ACTIVE = False


class AdapterProtocolFailure(BaseException):
    """Fatal recorder/protocol failure which upstream must not retry or hide."""


def _pages(doc_dir: str | Path) -> list[tuple[int, Path, Path]]:
    root = Path(doc_dir).resolve()
    result = []
    for directory in root.glob('MinerU_Page*'):
        page = int(directory.name.removeprefix('MinerU_Page'))
        content = directory / f'{page}_content_list.json'
        if not content.is_file():
            raise FileNotFoundError(content)
        images = [root / f'{page}.{suffix}' for suffix in ('jpeg', 'jpg', 'png')]
        image = next((item for item in images if item.is_file()), None)
        if image is None:
            raise FileNotFoundError(f'No whole-page image for {root}, page {page}')
        result.append((page, content, image))
    result.sort()
    if not result:
        raise FileNotFoundError(f'No MinerU_Page* assets under {root}')
    if [item[0] for item in result] != list(range(1, result[-1][0] + 1)):
        raise ValueError(f'Non-contiguous MinerU page numbering under {root}')
    image_pages = {
        int(path.stem) for path in root.iterdir()
        if path.suffix.lower() in {'.jpeg', '.jpg', '.png'} and path.stem.isdigit()
    }
    if {item[0] for item in result} != image_pages:
        raise ValueError(f'MinerU/page-image coverage mismatch under {root}')
    return result


def inspect_assets(mineru_doc_dir: str | Path) -> dict[str, Any]:
    """Validate all pages and referenced crops without importing model libraries."""
    pages = _pages(mineru_doc_dir)
    types: Counter = Counter()
    crop_count = 0
    for _, content, _ in pages:
        blocks = json.loads(content.read_text())
        if not isinstance(blocks, list):
            raise ValueError(f'Expected legacy content list: {content}')
        for block in blocks:
            types[str(block.get('type'))] += 1
            if block.get('img_path'):
                crop = (content.parent / block['img_path']).resolve()
                if not crop.is_file():
                    raise FileNotFoundError(crop)
                crop_count += 1
    return {'pages': [item[0] for item in pages], 'block_types': dict(types),
            'crop_count': crop_count, 'format': 'legacy_mineru_content_list'}


def _import_upstream(upstream_dir: str | Path) -> None:
    upstream = Path(upstream_dir).resolve()
    commit = subprocess.check_output(
        ['git', '-C', str(upstream), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != UPSTREAM_COMMIT:
        raise RuntimeError(f'Unaudited DocPilot revision: {commit}')
    for name in ('app', 'utils'):
        loaded = sys.modules.get(name)
        if loaded is not None and not str(getattr(loaded, '__file__', '')).startswith(str(upstream) + '/'):
            raise RuntimeError(f'{name} import collision; use the isolated run_docpilot_sample interface')
    if str(upstream) not in sys.path:
        sys.path.insert(0, str(upstream))


def load_legacy_nodes(mineru_doc_dir: str | Path, doc_id: str) -> list[Any]:
    """Convert v1 block fields into the upstream loader's v2 block schema.

    Caller must first import the pinned upstream in an isolated process. No
    preprocessing/model inference occurs; page numbering comes from directory
    names, since every per-page legacy file has page_idx=0.
    """
    from app.schema import DocumentNode
    from app.workflow.mineru_loader import _block_to_node, _truncate

    nodes = []
    for page, content_path, image in _pages(mineru_doc_dir):
        blocks = json.loads(content_path.read_text())
        children, text_parts = [], []
        section_title = ''
        page_title = ''
        for index, block in enumerate(blocks):
            kind = block.get('type', 'text')
            if kind == 'text':
                kind = 'title' if block.get('text_level') else 'paragraph'
                content = {'text': block.get('text', '')}
            elif kind in {'image', 'table'}:
                content = {key: block.get(key, []) for key in (
                    'image_caption', 'image_footnote', 'table_caption', 'table_footnote')}
                if kind == 'image':
                    content['image_source'] = {'path': block.get('img_path')}
                else:
                    content['html'] = block.get('table_body', '')
            elif kind == 'equation':
                kind, content = 'paragraph', {'text': block.get('text', '')}
            elif kind == 'list':
                kind, content = 'paragraph', {'text': '\n'.join(block.get('list_items', []))}
            else:
                raise ValueError(f'Unsupported legacy block type {kind!r} in {content_path}')
            node = _block_to_node(doc_id, page, index,
                                  {'type': kind, 'content': content, 'bbox': block.get('bbox')},
                                  current_section_title=section_title, auto_dir=content_path.parent)
            if node is None:
                continue
            if node.node_type == 'section':
                section_title = node.title
                page_title = page_title or node.title
            node.metadata['legacy_content_list'] = str(content_path)
            node.metadata['legacy_bbox_scale'] = 1000
            children.append(node.node_id)
            if node.text:
                text_parts.append(node.text)
            nodes.append(node)
        md_path = content_path.parent / f'{page}.md'
        markdown = md_path.read_text() if md_path.exists() else ''
        page_text = ' '.join(text_parts)
        nodes.append(DocumentNode(
            node_id=f'{doc_id}::page::{page}', doc_id=doc_id, page=page,
            node_type='document', modality='mixed', title=page_title or f'Page {page}',
            text=_truncate(page_text, 4000), summary=_truncate(markdown or page_text, 320),
            children=children, metadata={'source': 'mineru', 'page_markdown': markdown,
                'mineru_page_index': page - 1, 'auto_dir': str(content_path.parent),
                'page_image_path': str(image), 'adapter_format': 'legacy_mineru_content_list'}))
    return nodes


def _completion_object(raw: Any) -> Any:
    if not isinstance(raw, dict) or not isinstance(raw.get('choices'), list) or not raw['choices']:
        raise AdapterProtocolFailure('Recorder must return an OpenAI completion dictionary')
    if not isinstance(raw.get('usage'), dict):
        raise AdapterProtocolFailure('Recorder completion has unknown token usage')
    for key in ('prompt_tokens', 'completion_tokens'):
        if type(raw['usage'].get(key)) is not int or raw['usage'][key] < 0:
            raise AdapterProtocolFailure(f'Invalid completion usage: {key}')
    from openai.types.chat import ChatCompletion
    try:
        return ChatCompletion.model_validate(raw)
    except Exception as exc:
        raise AdapterProtocolFailure(f'Invalid completion shape: {exc}') from exc


class _RecorderProxy:
    """Bridge upstream's synchronous create to the parent's async event loop."""

    def __init__(self, recorder: Any, loop: Any, llm: Any, model_alias: str):
        self.recorder, self.loop, self.llm = recorder, loop, llm
        self.model_alias = model_alias
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs: Any) -> Any:
        payload = dict(kwargs)
        if payload.get('model') != MODEL:
            raise AdapterProtocolFailure('DocPilot attempted to use another online model')
        payload['model'] = self.model_alias
        # Parent recorder enforces the shared 16384/no-thinking wire contract.
        stage = f'docpilot/{len(self.calls):03d}/step{self.llm.current_step}/{self.llm.current_call_source or "tool"}'
        entry = {'stage': stage, 'attempt': 1, 'step': self.llm.current_step,
                 'source': self.llm.current_call_source}
        self.calls.append(entry)
        future = asyncio.run_coroutine_threadsafe(
            self.recorder.complete(payload, stage=stage, attempt=1), self.loop)
        raw = future.result()
        result = _completion_object(raw)
        entry['response'] = raw
        return result


def _solve(sample: dict[str, Any], config: dict[str, Any], recorder: Any, loop: Any) -> dict[str, Any]:
    local = dict(config.get('docpilot') or {})
    source = sample.get('input', sample)
    question, doc_id = source['question'], source['doc_id']
    if not isinstance(question, str) or not question.strip():
        raise ValueError('DocPilot requires a nonempty question')
    if not isinstance(doc_id, str) or not doc_id or Path(doc_id).name != doc_id:
        raise ValueError('DocPilot doc_id must be a document filename')
    _import_upstream(local.get('upstream_dir', UPSTREAM_DIR))
    from app.agent.react import ReActAgent
    from app.config import ExtractConfig, NavigateConfig
    from app.llm import LLMClient, LLMConfig
    from app.run_logger import RunLogger
    from app.schema import BudgetState
    from app.tool import build_default_tool_collection
    from app.workflow.in_memory import InMemoryDocumentEnvironment

    workspace_value = local.get('workspace_dir', config.get('workspace_dir', config.get('artifact_dir')))
    if not workspace_value:
        raise ValueError('DocPilot requires a fresh per-sample workspace_dir')
    workspace = Path(workspace_value).resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    asset_root = Path(local.get('mineru_root', config.get('mineru_root', DEFAULT_ASSETS)))
    asset_dir = Path(local.get('mineru_doc_dir', asset_root / Path(doc_id).stem))
    assets = inspect_assets(asset_dir)
    nodes = load_legacy_nodes(asset_dir, doc_id)
    env = InMemoryDocumentEnvironment(nodes, workspace_dir=workspace)
    # Avoid even constructing OpenAI: the sole transport is the parent recorder.
    llm = LLMClient.__new__(LLMClient)
    llm.config = LLMConfig(enabled=True, provider='openai', protocol='json', model=MODEL,
        temperature=local.get('temperature', config.get('temperature', 0.0)),
        max_tokens=16384, max_attempts=1, seed=sample.get('seed', config.get('seed', 7)), reasoning='disabled',
        judge_model=MODEL, judge_max_tokens=16384, image_type='jpeg', response_format='json_object')
    llm.logger, llm.current_step, llm.current_call_source = None, None, None
    proxy = _RecorderProxy(recorder, loop, llm, config.get('model_alias', 'docmemo-model'))
    llm.client, llm.judge_client = proxy, None
    tools = build_default_tool_collection(
        llm_client=llm,
        navigate_config=NavigateConfig(top_k=None, modal='image', overview=False,
            page_thumbnail_size=512, page_thumbnail_type='jpeg', image_page_set_size=10),
        extract_config=ExtractConfig(if_enhanced=False, max_pages=4), workspace_dir=workspace)
    agent = ReActAgent(tools=tools, llm_client=llm)
    max_steps = local.get('max_steps', config.get('max_steps', 16))
    if type(max_steps) is not int or max_steps < 1:
        raise ValueError('DocPilot max_steps must be positive')
    logger = RunLogger(workspace / 'upstream.log')
    started = time.monotonic()
    try:
        state = asyncio.run(agent.solve(question, env, [doc_id],
            budget=BudgetState(max_steps=max_steps, image_type='jpeg'), logger=logger))
        answer = state.candidate_answer.answer if state.candidate_answer else ''
        generations = [entry for entry in proxy.calls
                       if entry['source'] == 'answer_generation' and 'response' in entry]
        last_generation = generations[-1]['response']['choices'][0] if generations else {}
        raw = last_generation.get('message', {}).get('content', '') or ''
        finish = last_generation.get('finish_reason')
        parsed = {'answer': answer, 'status': 'success' if answer else 'missing_terminal',
            'response_type': 'docpilot_native_state', 'repair': None,
            'reason': 'author_candidate_answer_after_native_recovery_and_verification',
            'native_candidate': state.candidate_answer.to_dict() if state.candidate_answer else None,
            'raw_source': 'last_answer_generation' if generations else 'no_answer_generation'}
        qa_pages = sorted({evidence.page for evidence in state.evidence_store.values()})
        read_pages = [page for entry in state.history
                     if entry['action']['action_type'] == 'extract'
                     for page in entry['observation'].get('payload', {}).get('pages', [])]
        return {'sample_id': sample.get('sample_id'), 'method': 'docpilot',
            'input': {'question': question, 'doc_id': doc_id},
            'execution_status': 'success' if answer else 'failed',
            'predicted_answer': answer, 'final_answer': answer, 'answer': answer,
            'raw_final_response': raw, 'final_finish_reason': finish,
            'final_truncated': finish == 'length', 'final_extraction': parsed,
            'terminal_parser': 'docpilot_native_state_v1',
            'pages_for_qa': qa_pages, 'reading_pages': len(read_pages),
            'elapsed_seconds': time.monotonic() - started,
            'steps': state.history, 'state': state.to_dict(), 'assets': assets,
            'calls': proxy.calls, 'adapter_completion_calls': len(proxy.calls),
            'upstream_commit': UPSTREAM_COMMIT, 'model': MODEL,
            'variant': 'DocPilot-legacyMinerU-same9B', 'workspace_dir': str(workspace),
            'policy_deviations': ['existing MinerU 2.5 legacy assets converted to author node schema',
                'all online modules including self-verification share Qwen3.5-9B',
                '16-step/common 64-call and 16384-token budget; no thinking',
                'request retries disabled; fatal recorder exceptions bypass upstream recovery',
                'author native candidate extraction; common terminal parser does not support its answer field'],
            'settings': {'max_steps': max_steps, 'max_tokens': 16384, 'enable_thinking': False,
                'temperature': llm.config.temperature, 'seed': llm.config.seed,
                'navigate_top_k': None, 'thumbnail_size': 512, 'image_page_set_size': 10,
                'extract_enhanced': False, 'extract_max_pages': 4}}
    finally:
        logger.close()


async def run(sample: dict, config: dict, recorder: Any) -> dict:
    """Run in the parent's isolated worker; every request passes its recorder.

    Input is sample['input'] or sample, containing only question/doc_id. Config
    needs artifact_dir or workspace_dir; optional docpilot overrides are upstream_dir,
    mineru_doc_dir, workspace_dir, max_steps and temperature. The common parent
    recorder owns the 64-call cap and the 16384-token/no-thinking normalization.
    Fatal recorder BaseExceptions propagate unchanged; no inference is started
    by importing this module or calling inspect_assets/load_legacy_nodes.
    """
    global _ACTIVE
    if _ACTIVE:
        raise RuntimeError('DocPilot requires a sequential isolated worker')
    _ACTIVE = True
    try:
        return await asyncio.to_thread(_solve, sample, config, recorder, asyncio.get_running_loop())
    finally:
        _ACTIVE = False


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--inspect-assets':
        print(json.dumps(inspect_assets(sys.argv[2]), ensure_ascii=False))
    else:
        raise SystemExit('Use --inspect-assets DOC_DIR for CPU validation, or import async run.')
