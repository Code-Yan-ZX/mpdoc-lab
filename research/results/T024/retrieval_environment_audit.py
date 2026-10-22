"""Explain first-pass retrieval environment mismatch without model inference."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
ART = Path('/home/yzx/doct/artifacts')
OUT = ROOT / 'research/results/T024'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate-records', type=Path, default=OUT / 'candidate_provenance.jsonl')
    parser.add_argument('--output', type=Path, default=OUT / 'retrieval_environment_audit.json')
    args = parser.parse_args()
    freeze_path = ROOT / 'research/results/T021/run_freeze.json'
    frozen = json.loads(freeze_path.read_text())['config']
    dependencies = frozen['dependencies']
    old_path = ROOT / 'research/results/T021/revision_v2/formal/sd/results.jsonl'
    old = {row['sample_id']: row for row in rows(old_path)}
    fresh = rows(args.candidate_records)
    command_path = ROOT / 'research/results/T021/executed_commands.jsonl'
    commands = [row for row in rows(command_path) if 'src.t021.worker' in row['command']
                and '--method' in row['command'] and 'sd' in row['command']
                and str(ROOT / 'research/results/T021/formal/sd') in row['command']]
    assert commands and all(row['command'][0] == str(ART / 'envs/docmemo/bin/python') for row in commands)
    environments = {}
    sources = {}
    for name in ['mpdoc', 'docmemo']:
        executable = ART / 'envs' / name / 'bin/python'
        code = ('import importlib.metadata as m,json;'
                'print(json.dumps({n:m.version(n) for n in '
                '["torch","transformers","peft","colpali-engine"]}))')
        environments[name] = {'executable': str(executable),
                              'current_packages': json.loads(subprocess.check_output([str(executable), '-c', code], text=True)),
                              'T021_frozen_packages': {key: dependencies['environments'][name]['packages'][key]
                                                      for key in ['torch', 'transformers', 'peft', 'colpali-engine']}}
        prefix = ART / 'envs' / name / 'lib/python3.10/site-packages'
        for relative in ['colpali_engine/models/qwen2_5/colqwen2_5/modeling_colqwen2_5.py',
                         'colpali_engine/models/qwen2_5/colqwen2_5/processing_colqwen2_5.py',
                         'transformers/models/qwen2_5_vl/modeling_qwen2_5_vl.py']:
            path = prefix / relative
            sources[str(path)] = {'sha256': sha(path), 'bytes': path.stat().st_size}
    models = {}
    for name in ['colqwen2.5-v0.2_adapter', 'colqwen2.5_base']:
        checks = {}
        for kind in ['control_files', 'weights']:
            inventory = dependencies['models'][name][kind]
            changed = []
            for relative, expected in inventory['files'].items():
                path = Path(inventory['root']) / relative
                stat = path.stat()
                actual = {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
                if 'sha256' in expected:
                    actual['sha256'] = sha(path)
                if any(actual.get(key) != value for key, value in expected.items() if key != 'symlink_target'):
                    changed.append({'path': str(path), 'expected': expected, 'actual': actual})
            checks[kind] = {'compared': len(inventory['files']), 'changed': changed,
                            'verification': inventory['verification']}
        models[name] = checks
    inventory = dependencies['static_assets']['page_embeddings']
    embedding_stats = []
    for relative, expected in inventory['files'].items():
        path = Path(inventory['root']) / relative
        stat = path.stat()
        actual = {'bytes': stat.st_size, 'mtime_ns': stat.st_mtime_ns}
        if any(actual.get(key) != value for key, value in expected.items() if key != 'symlink_target'):
            embedding_stats.append({'path': str(path), 'expected': expected, 'actual': actual})
    examples = []
    for item in fresh:
        original = old[item['sample_id']]
        previous = original['candidates'][0]['candidates']
        if set(previous) == set(item['candidate_pages']):
            continue
        trace_path = Path(original['trace_path'])
        assert sha(trace_path) == original['trace_sha256']
        trace = json.loads(trace_path.read_text())
        public = item['public_input']
        assert {key: trace['input'][key] for key in ['doc_id', 'question']} == public
        assert original['candidates'][0]['question_used'] == public['question']
        examples.append({'sample_id': item['sample_id'], 'public_input': public,
                         'trace_path': str(trace_path), 'trace_sha256': sha(trace_path),
                         'old_config': {key: trace['config'][key] for key in [
                             'source', 'source_commit', 'embedding_placement', 'data_base_path',
                             'embeddings_dir', 'max_page_retrieval', 'seed']},
                         'fresh_embedding_path': item['embedding_path'],
                         'fresh_embedding_sha256': item['embedding_sha256'],
                         'old_candidates': previous, 'fresh_candidates': item['candidate_pages'],
                         'old_only_pages': sorted(set(previous) - set(item['candidate_pages'])),
                         'fresh_only_pages': sorted(set(item['candidate_pages']) - set(previous))})
        if len(examples) == 3:
            break
    from safetensors import safe_open
    projection_keys = {}
    for path in [ART / 'models/colqwen2.5-v0.2/adapter_model.safetensors',
                 ART / 'models/colqwen2.5-base/model-00002-of-00002.safetensors']:
        with safe_open(path, framework='pt', device='cpu') as handle:
            projection_keys[str(path)] = {
                key: {'shape': handle.get_slice(key).get_shape(),
                      'dtype': handle.get_slice(key).get_dtype()}
                for key in handle.keys() if 'custom_text_proj' in key}
    result = {
        'finding': 'First pass used mpdoc environment, whereas the fixed T021 SD online worker used docmemo environment.',
        'status': 'First-pass candidates must be retained as an excluded preflight; no downstream generation has used them.',
        'T021_formal_SD_command_evidence': commands,
        'environments': environments, 'source_sha256': sources,
        'models_vs_T021': models,
        'page_embeddings_vs_T021': {'compared': len(inventory['files']), 'changed_stats': embedding_stats,
                                   'limitation': 'Historical snapshot records size/mtime only; no old tensor byte hashes.'},
        'projection_checkpoint_keys': projection_keys,
        'source_behavior_difference': {
            'docmemo_colpali_0_3_9': 'inherits Qwen2_5_VLForConditionalGeneration; explicit get_rope_index and inner_forward',
            'mpdoc_colpali_0_3_18': 'inherits Qwen2_5_VLModel; native model forward plus checkpoint key conversion',
            'precision': 'Both current first-pass and original T021 helper request CPU float32; version/implementation differences are real.',
            'random_initialization': 'Both custom projection weight and bias exist in the base checkpoint; no missing/unexpected initialization warning was emitted in first-pass logs. No evidence establishes random missing projection weights.',
            'loaded_model_identity_limit': 'No per-process loaded model tensor fingerprint was recorded by T021 or the two first-pass processes; equality of runtime states cannot be proved from these records.'},
        'three_original_set_discrepancies': examples,
        'rank_warning': 'Use set discrepancies as evidence of exposure changes; rank-only differences disappear when summaries are formatted in physical page order.',
        'no_new_query_encodings': True, 'no_llm_requests': True,
        'input_sha256': {str(path): sha(path) for path in [freeze_path, old_path, command_path, args.candidate_records, Path(__file__)]},
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'finding': result['finding'], 'examples': len(examples),
                      'changed_page_embedding_stats': len(embedding_stats), 'output': str(args.output)}))


if __name__ == '__main__':
    main()
