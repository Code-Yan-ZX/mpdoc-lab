"""Fresh official candidate retrieval, stopped before any LLM request.

The original official reply computes the query embedding, page scores and top-k.
Only its LLM entry point is replaced with a capture-and-stop function. The query
encoder placement/dtype is the frozen T021 SD CPU float32 adaptation. The output
is an experimental candidate resource, never a replacement historical baseline.
Run in a separate process because upstream package names are shared.
"""
from __future__ import annotations

import argparse
import contextlib
from datetime import datetime, timezone
import hashlib
import io
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts')
OUT = ROOT / 'research/results/T024'
CACHE = ROOT / 'data/MMLongBench/query_top_pages/top_pages_k30_full.json'
OFFICIAL = ART / 'SimpleDoc'
SUMMARY = ART / 'mmlb/qwen35_9b/summaries'
EXPECTED_PYTHON = ART / 'envs/docmemo/bin/python3.10'
EXPECTED_PACKAGES = {'torch': '2.6.0', 'transformers': '4.50.3',
                     'colpali-engine': '0.3.9', 'peft': '0.14.0'}


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(',', ':')).encode()).hexdigest()


def rows(path):
    if not Path(path).exists():
        return []
    return [json.loads(line) for line in Path(path).read_text().splitlines()
            if line.strip()]


def append(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open('a') as handle:
        handle.write(json.dumps(value, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def runtime_environment():
    executable = Path(sys.executable)
    resolved = executable.resolve()
    if resolved != EXPECTED_PYTHON.resolve() or executable.parent != EXPECTED_PYTHON.parent:
        raise RuntimeError('T024 online retrieval requires the T021 SD docmemo interpreter')
    versions = {name: importlib.metadata.version(name) for name in EXPECTED_PACKAGES}
    if versions != EXPECTED_PACKAGES:
        raise RuntimeError('T024 online retrieval package versions differ from fixed T021 SD: '
                           + json.dumps(versions, sort_keys=True))
    expected_env = {'CUDA_VISIBLE_DEVICES': '', 'HF_HUB_OFFLINE': '1',
                    'TOKENIZERS_PARALLELISM': 'false', 'OMP_NUM_THREADS': '4',
                    'OPENBLAS_NUM_THREADS': '4'}
    actual_env = {key: os.environ.get(key) for key in expected_env}
    if actual_env != expected_env:
        raise RuntimeError('T024 online retrieval environment differs from fixed T021 SD: '
                           + json.dumps(actual_env, sort_keys=True))
    stat = executable.stat()
    prefix = ART / 'envs/docmemo/lib/python3.10/site-packages'
    relatives = [
        'colpali_engine/models/qwen2_5/colqwen2_5/modeling_colqwen2_5.py',
        'colpali_engine/models/qwen2_5/colqwen2_5/processing_colqwen2_5.py',
        'colpali_engine/utils/processing_utils.py',
        'transformers/modeling_utils.py',
        'transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py',
        'transformers/models/qwen2_5_vl/configuration_qwen2_5_vl.py',
        'peft/peft_model.py', 'peft/utils/save_and_load.py',
    ]
    return {
        'sys_executable': str(executable), 'resolved_executable': str(resolved),
        'expected_resolved_executable': str(EXPECTED_PYTHON.resolve()),
        'executable_stat': {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns},
        'python_version': sys.version.split()[0], 'packages': versions,
        'environment': actual_env,
        'third_party_sources': {str(prefix / relative): {
            'sha256': sha(prefix / relative), 'bytes': (prefix / relative).stat().st_size}
            for relative in relatives},
        'T021_SD_environment_match': True,
        'T021_SD_command_evidence': str(ROOT / 'research/results/T021/executed_commands.jsonl'),
    }


def describe():
    environment = runtime_environment()
    paths = [Path(__file__), ROOT / 'src/t021/baselines.py',
             OFFICIAL / 'agent/retriever_agent.py',
             OFFICIAL / 'modules/step02_page_retrieval.py',
             ROOT / 'agent/retriever_agent.py',
             ROOT / 'modules/step02_page_retrieval.py',
             ROOT / 'preprocess/generate_query_top_pages.py', CACHE,
             ART / 'gen_top30.sh', ART / 'gen_top30.log',
             ART / 'models/colqwen2.5-v0.2/adapter_config.json',
             ART / 'models/colqwen2.5-v0.2/tokenizer.json',
             ART / 'models/colqwen2.5-base/config.json']
    return {
        'version': 'T024_candidate_resource_provenance_v2_docmemo_environment',
        'runtime_environment': environment,
        'official_repository': str(OFFICIAL),
        'official_commit': subprocess.check_output(
            ['git', '-C', str(OFFICIAL), 'rev-parse', 'HEAD'], text=True).strip(),
        'files': {str(path): {'sha256': sha(path), 'bytes': path.stat().st_size}
                  for path in paths},
        'cached_source': {
            'path': str(CACHE), 'generation_script': str(ART / 'gen_top30.sh'),
            'generation_log': str(ART / 'gen_top30.log'),
            'recorded_device': 'CUDA_VISIBLE_DEVICES=1, --device cuda',
            'generation_dtype_from_source': 'torch.bfloat16 for CUDA',
            'algorithm': 'one original-question query embedding; stable top30 of MaxSim scores',
        },
        'online_source': {
            'reply': str(OFFICIAL / 'agent/retriever_agent.py') + ':custom_generate_reply',
            'encoder': str(ROOT / 'src/t021/baselines.py') + ':_cpu_embedding',
            'device': 'cpu', 'query_model_dtype': 'torch.float32',
            'score_operand_dtype': 'torch.float32', 'threads': 4,
            'same_as_T021_fixed_SD_online_definition': True,
            'environment': 'docmemo: torch2.6.0, transformers4.50.3, colpali0.3.9, peft0.14.0',
            'original_official_constructor': 'auto CUDA/CPU; model torch.bfloat16',
            'scope': 'Fresh online candidates under the T021 SD CPU adaptation; '
                     'not a bitwise replication of original official CUDA inference.',
        },
        'presentation': 'Both prompt formatters sort page identifiers numerically; '
                        'rank-order differences alone do not change the navigation prompt.',
        'no_new_method': True,
        'llm_requests': 0,
        'model_weight_stat_inventory': {
            str(path): {'bytes': path.stat().st_size, 'mtime_ns': path.stat().st_mtime_ns}
            for directory in ['colqwen2.5-v0.2', 'colqwen2.5-base']
            for path in sorted((ART / 'models' / directory).rglob('*'))
            if path.is_file() and path.suffix in {'.safetensors', '.bin'}
        },
        'historical_model_binding_reference': {
            'path': str(ROOT / 'research/results/T021/run_freeze.json'),
            'sha256': sha(ROOT / 'research/results/T021/run_freeze.json'),
            'scope': 'Historical model inventory reference; no claim that current weight '
                     'bytes were newly rehashed in this CPU candidate diagnostic.',
        },
    }


class CapturedCandidates(Exception):
    pass


def verify_freeze(freeze_path, cohort_path):
    frozen = json.loads(freeze_path.read_text())
    if frozen.get('cohort_sha256') != sha(cohort_path):
        raise RuntimeError('Retrieval cohort differs from the phase-A freeze')
    if 'cohort_path' in frozen and Path(frozen['cohort_path']).resolve() != cohort_path.resolve():
        raise RuntimeError('Retrieval cohort path differs from the phase-A freeze')
    for key in ['sources', 'resources']:
        for name, binding in frozen.get(key, {}).items():
            path = Path(name)
            if not path.is_absolute():
                path = ROOT / path
            expected = binding if isinstance(binding, str) else binding['sha256']
            if sha(path) != expected:
                raise RuntimeError('Retrieval frozen source/resource changed: ' + str(path))
    inventory_path = Path(frozen.get('model_stat_inventory_path',
                                    freeze_path.with_name('retrieval_model_stat_inventory.json')))
    if not inventory_path.is_absolute():
        inventory_path = ROOT / inventory_path
    if inventory_path.exists():
        for name, expected in json.loads(inventory_path.read_text()).items():
            stat = Path(name).stat()
            if {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns} != expected:
                raise RuntimeError('Retrieval model weight stat changed: ' + name)
    return frozen


def write_online_cache(path, completed):
    entries = {}
    for item in completed.values():
        public = item['public_input']
        entries[item['identity_key']] = {**public, 'top_pages': item['candidate_pages']}
    payload = {'embedding_model': str(ART / 'models/colqwen2.5-v0.2'),
               'model_ref': str(ART / 'models/colqwen2.5-v0.2'),
               'max_page_retrieval': 30, 'entries': entries, 'missing_docs': [],
               'provenance': 'T024 fresh official custom_generate_reply; T021 SD CPU float32 adapter'}
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def online(cohort_path, freeze_path, output, cache_output, summary_dir, limit):
    # Must happen before importing torch or the upstream model libraries.
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.path.insert(0, str(ROOT))
    verify_freeze(freeze_path, cohort_path)
    manifest = describe()
    manifest['cohort_path'] = str(cohort_path.resolve())
    manifest['cohort_sha256'] = sha(cohort_path)
    manifest['retrieval_freeze_path'] = str(freeze_path.resolve())
    manifest['retrieval_freeze_sha256'] = sha(freeze_path)
    manifest['summary_directory'] = str(summary_dir.resolve())
    manifest_path = output.with_name('online_source_manifest.json')
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    if manifest_path.exists():
        if json.loads(manifest_path.read_text()) != manifest:
            raise RuntimeError('Online source binding changed; no retrieval is allowed')
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')

    cohort = rows(cohort_path)
    cases = cohort[:limit] if limit else cohort
    completed = {row['sample_id']: row for row in rows(output)}
    ledger = output.with_name('online_requests.jsonl')
    starts = {row['sample_id'] for row in rows(ledger) if row['event'] == 'start'}
    ends = {row['sample_id'] for row in rows(ledger) if row['event'] == 'end'}
    errors = {row['sample_id'] for row in rows(ledger)
              if row['event'] == 'end' and row.get('status') != 'complete'}
    if starts - ends:
        raise RuntimeError('Unresolved local retrieval attempts: ' + str(sorted(starts - ends)))
    if completed.keys() - ends:
        raise RuntimeError('Candidate output lacks terminal ledger record')
    if errors:
        raise RuntimeError('Terminal local retrieval errors require review; refusing retry: '
                           + str(sorted(errors)))
    write_online_cache(cache_output, completed)
    pending = [case for case in cases if case['sample_id'] not in completed]
    if not pending:
        print(json.dumps({'new_online_queries': 0, 'total_completed': len(completed)}))
        return

    network_attempts = []

    def deny_network(*args, **kwargs):
        network_attempts.append(True)
        raise RuntimeError('Candidate-only process prohibits network requests')

    run_started = time.perf_counter()
    sessions = output.with_name('online_sessions.jsonl')
    excluded_sessions = OUT / 'preflight_mpdoc/online_sessions.jsonl'
    excluded_wall_seconds = sum(row['process_wall_seconds'] for row in rows(excluded_sessions))
    prior_wall_seconds = excluded_wall_seconds + sum(row['process_wall_seconds'] for row in rows(sessions))
    load_seconds = None
    cache_read_wall_seconds = None
    new_queries = 0

    def check_budget():
        if prior_wall_seconds + time.perf_counter() - run_started >= 7200:
            raise RuntimeError('Frozen online preparation wall budget of 7200 seconds exhausted')

    @contextlib.contextmanager
    def record_session():
        status = 'complete'
        try:
            yield
        except BaseException:
            status = 'error'
            raise
        finally:
            append(sessions, {
                'new_online_queries': new_queries, 'status': status,
                'cohort_sha256': sha(cohort_path), 'retrieval_freeze_sha256': sha(freeze_path),
                'source_manifest_sha256': sha(manifest_path),
                'model_load_wall_seconds': load_seconds,
                'cache_read_wall_seconds': cache_read_wall_seconds,
                'process_wall_seconds': time.perf_counter() - run_started,
                'prior_process_wall_seconds': prior_wall_seconds,
                'excluded_mpdoc_preflight_wall_seconds': excluded_wall_seconds,
                'wall_budget_seconds': 7200,
                'network_attempts': len(network_attempts), 'llm_requests': 0,
                'created_utc': datetime.now(timezone.utc).isoformat()})

    check_budget()
    with record_session(), patch.object(socket, 'create_connection', deny_network), \
            patch.object(socket.socket, 'connect', deny_network):
        import torch
        from src.t021 import baselines

        retriever, _, _ = baselines._load('sd')
        load_started = time.perf_counter()
        model, processor = baselines._cpu_embedding()
        load_seconds = time.perf_counter() - load_started
        score_function = processor.score_multi_vector
        query_processing = processor.process_queries
        forward_function = model.forward
        load_function = torch.load
        score_trace = {}
        timings = {}

        def queries_traced(*args, **kwargs):
            started = time.perf_counter()
            result = query_processing(*args, **kwargs)
            timings['query_processing_wall_seconds'] = time.perf_counter() - started
            return result

        def forward_traced(*args, **kwargs):
            started = time.perf_counter()
            result = forward_function(*args, **kwargs)
            timings['query_embedding_wall_seconds'] = time.perf_counter() - started
            return result

        def load_traced(*args, **kwargs):
            started = time.perf_counter()
            result = load_function(*args, **kwargs)
            timings['page_embeddings_load_wall_seconds'] = time.perf_counter() - started
            return result

        def score_traced(queries, pages, *args, **kwargs):
            started = time.perf_counter()
            scores = score_function(queries, pages, *args, **kwargs)
            timings['maxsim_wall_seconds'] = time.perf_counter() - started
            score_trace['scores'] = scores.squeeze(0).tolist()
            score_trace['page_count'] = len(pages)
            score_trace['page_embedding_container_type'] = type(pages).__name__
            score_trace['page_embedding_dtype_before_adaptation'] = (
                str(pages.dtype) if isinstance(pages, torch.Tensor)
                else sorted({str(page.dtype) for page in pages}))
            score_trace['query_embedding_dtype'] = (
                str(queries.dtype) if isinstance(queries, torch.Tensor)
                else sorted({str(query.dtype) for query in queries}))
            return scores

        processor.score_multi_vector = score_traced
        processor.process_queries = queries_traced
        model.forward = forward_traced
        torch.load = load_traced
        capture = {}

        def capture_and_stop(question, summaries, *args, **kwargs):
            capture['question'] = question
            capture['candidate_pages'] = [int(page) for page in summaries]
            capture['presented_pages'] = [int(page) for page, item in sorted(
                summaries.items(), key=lambda value: int(value[0]))
                if isinstance(item, dict) and item.get('summary')]
            capture['summary_payload_sha256'] = digest(summaries)
            raise CapturedCandidates()

        retriever.query_llm_for_page_retrieval = capture_and_stop
        args = SimpleNamespace(
            summaries_dir=str(summary_dir),
            data_base_path=str(ROOT / 'data/MMLongBench/documents'),
            use_embedding_based_retrieval=True, max_page_retrieval=30,
            retrieval_model='not_called', max_tokens_retrieval=16384,
            retrieval_prompt_file=str(ROOT / 'prompts/page_retrieval_prompt.txt'))
        agent = SimpleNamespace(args=args, device=torch.device('cpu'),
                                processor_emb=processor, model_emb=model, client=None)
        cache_started = time.perf_counter()
        cache = json.loads(CACHE.read_text())['entries']
        cache_read_wall_seconds = time.perf_counter() - cache_started
        for case in pending:
            check_budget()
            sample_id = case['sample_id']
            public = {key: case['input'][key] for key in ['doc_id', 'question']}
            embedding = ROOT / 'data/MMLongBench/embeddings' / public['doc_id'].replace('.pdf', '.pt')
            summary = summary_dir / (public['doc_id'] + '.json')
            identity = hashlib.sha1((public['doc_id'] + '\n' + public['question']).encode()).hexdigest()
            cached_started = time.perf_counter()
            cached = cache[identity]['top_pages'][:30]
            cached_lookup_wall_seconds = time.perf_counter() - cached_started
            event_base = {'sample_id': sample_id, 'public_input_sha256': digest(public),
                          'source_manifest_sha256': sha(manifest_path),
                          'retrieval_freeze_sha256': sha(freeze_path)}
            append(ledger, {'event': 'start', **event_base,
                            'created_utc': datetime.now(timezone.utc).isoformat()})
            capture.clear()
            score_trace.clear()
            timings.clear()
            wall_started = time.perf_counter()
            cpu_started = time.process_time()
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    retriever.custom_generate_reply(
                        agent, [{'content': json.dumps(public, ensure_ascii=False)}], None, None)
                raise AssertionError('Official retrieval did not reach the LLM capture')
            except CapturedCandidates:
                pass
            except BaseException as error:
                append(ledger, {'event': 'end', **event_base, 'status': 'error',
                                'error': type(error).__name__ + ': ' + str(error)})
                raise
            online_wall_seconds = time.perf_counter() - wall_started
            online_cpu_seconds = time.process_time() - cpu_started
            candidates = capture['candidate_pages']
            stable_rank = [page for page, _ in sorted(
                enumerate(score_trace['scores'], 1), key=lambda pair: pair[1], reverse=True)[:30]]
            assert candidates == stable_rank
            assert capture['question'] == public['question']
            assert len(candidates) == min(30, score_trace['page_count'])
            assert not network_attempts
            record = {
                **event_base, 'public_input': public, 'identity_key': identity,
                'candidate_pages': candidates, 'presented_pages': capture['presented_pages'],
                'summary_payload_sha256': capture['summary_payload_sha256'],
                'cached_candidate_pages': cached,
                'same_candidate_set': set(candidates) == set(cached),
                'same_candidate_rank': candidates == cached,
                'intersection_pages': len(set(candidates) & set(cached)),
                'embedding_path': str(embedding), 'embedding_sha256': sha(embedding),
                'summary_path': str(summary), 'summary_sha256': sha(summary),
                'score_trace': score_trace.copy(),
                'wall_seconds': online_wall_seconds,
                'cpu_seconds': online_cpu_seconds,
                'timing': {**timings, 'cached_lookup_wall_seconds': cached_lookup_wall_seconds},
                'cache_read_wall_seconds_in_this_process': cache_read_wall_seconds,
                'model_load_wall_seconds_in_this_process': load_seconds,
                'llm_requests': 0, 'network_attempts': 0,
                'created_utc': datetime.now(timezone.utc).isoformat(),
            }
            append(output, record)
            completed[sample_id] = record
            new_queries += 1
            write_online_cache(cache_output, completed)
            append(ledger, {'event': 'end', **event_base, 'status': 'complete',
                            'record_sha256': digest(record)})
            print(json.dumps({'sample_id': sample_id, 'same_candidate_set': record['same_candidate_set'],
                              'wall_seconds': record['wall_seconds'], 'completed': len(completed)}), flush=True)
        check_budget()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['describe', 'online'])
    parser.add_argument('--cohort', type=Path, default=OUT / 'input.jsonl')
    parser.add_argument('--freeze', type=Path, default=OUT / 'retrieval_freeze_v2.json')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--cache-output', type=Path, default=OUT / 'online_cache.json')
    parser.add_argument('--summary-dir', type=Path, default=SUMMARY)
    parser.add_argument('--limit', type=int, default=0,
                        help='First N frozen cases; zero means all frozen cases')
    args = parser.parse_args()
    if args.command == 'describe':
        output = args.output or OUT / 'candidate_provenance.json'
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(describe(), indent=2, ensure_ascii=False) + '\n')
        print(output)
    else:
        online(args.cohort, args.freeze, args.output or OUT / 'candidate_provenance.jsonl',
               args.cache_output, args.summary_dir, args.limit)


if __name__ == '__main__':
    main()
