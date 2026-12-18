"""CPU-only, offline checkpoint/processor identity and 14-case prompt audit."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.t063.official_runtime import OfficialRunner

ART = Path('/home/yzx/doct/artifacts/T063')
BASE = Path('/home/yzx/doct/artifacts/models/Qwen3-VL-8B-Instruct')
TRAINED = ART/'models/InSight-doc-8B'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
        separators=(',', ':')).encode()).hexdigest()


def differences(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        result = []
        for key in sorted(set(a)|set(b)):
            key_path = path+'/'+key
            if key not in a or key not in b:
                result.append(dict(path=key_path, base=a.get(key), trained=b.get(key),
                                   base_present=key in a, trained_present=key in b))
            else:
                result.extend(differences(a[key], b[key], key_path))
        return result
    return [] if a == b else [dict(path=path, base=a, trained=b)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default=str(BASE))
    parser.add_argument('--trained', default=str(TRAINED))
    parser.add_argument('--output', default=str(ART/'model_processor_identity.json'))
    args = parser.parse_args()
    base, trained = Path(args.base), Path(args.trained)
    base_runner, trained_runner = OfficialRunner(base), OfficialRunner(trained)
    config_base = json.loads((base/'config.json').read_text())
    config_trained = json.loads((trained/'config.json').read_text())
    config_diffs = differences(config_base, config_trained)
    permitted = {'/dtype', '/text_config/dtype', '/vision_config/dtype',
                 '/transformers_version', '/eos_token_id', '/pad_token_id'}
    unpermitted_config = [d for d in config_diffs if d['path'] not in permitted]
    vocab_base, vocab_trained = base_runner.tokenizer.get_vocab(), trained_runner.tokenizer.get_vocab()
    image_base = base_runner.processor.image_processor.to_dict()
    image_trained = trained_runner.processor.image_processor.to_dict()
    processor_diffs = differences(image_base, image_trained)
    metadata_keys = {'/_processor_class', '/name_or_path', '/_name_or_path'}
    tensor_path = ART/'processor_tensor_equivalence.json'
    tensor_check = json.loads(tensor_path.read_text())
    tensor_check_ok = (tensor_check['status']=='PASS' and tensor_check['total_pages']==494
        and len(tensor_check['cases'])==14 and tensor_check['model_requests']==0
        and tensor_check['gpu_queries']==0
        and tensor_check['public_cases_sha256']==sha(ART/'public_cases.jsonl')
        # JSON receipts represent tuple-valued processor attributes as lists.
        # Compare all keys/values in the same lossless JSON representation.
        and canonical_sha(tensor_check['base_image_processor'])==canonical_sha(image_base)
        and canonical_sha(tensor_check['trained_image_processor'])==canonical_sha(image_trained))
    empirical_default_keys = {'/data_format', '/default_to_square'} if tensor_check_ok else set()
    functional_processor_diffs = [d for d in processor_diffs
        if d['path'] not in metadata_keys|empirical_default_keys]
    tokenizer_equal = vocab_base == vocab_trained
    templates_equal = base_runner.tokenizer.chat_template == trained_runner.tokenizer.chat_template
    added_equal = base_runner.tokenizer.get_added_vocab() == trained_runner.tokenizer.get_added_vocab()
    processor_templates_equal = base_runner.processor.chat_template == trained_runner.processor.chat_template

    filenames = sorted({p.name for p in base.iterdir() if p.is_file()}
                       |{p.name for p in trained.iterdir() if p.is_file()})
    files = []
    for name in filenames:
        if '.safetensors' in name or name.startswith('.') or name.endswith('.partial'):
            continue
        bp, tp = base/name, trained/name
        bh, th = sha(bp) if bp.exists() else None, sha(tp) if tp.exists() else None
        files.append(dict(file=name, base_sha256=bh, trained_sha256=th,
                          byte_identical=bh == th if bh and th else None,
                          base_present=bp.exists(), trained_present=tp.exists()))

    enc_base = json.loads((ART/'author_encoding_check_base.json').read_text())
    enc_trained = json.loads((ART/'author_encoding_check_insight.json').read_text())
    by_id = {c['sample_id']:c for c in enc_trained['cases']}
    comparisons = []
    for b in enc_base['cases']:
        t = by_id[b['sample_id']]
        comparisons.append(dict(sample_id=b['sample_id'], n_pages=b['n_pages'],
            source_prompt_ids_sha256_base=b['prompt_sha256'],
            source_prompt_ids_sha256_trained=t['prompt_sha256'],
            source_prompt_ids_identical=b['prompt_sha256']==t['prompt_sha256'],
            base_source_tokens=b['source_prompt_tokens'], trained_source_tokens=t['source_prompt_tokens'],
            base_backend_tokens=b['backend_prompt_tokens_before_mm_expansion'],
            trained_backend_tokens=t['backend_prompt_tokens_before_mm_expansion'],
            both_preserve_all_pages=b['full_document_order_preserved'] and t['full_document_order_preserved'],
            base_initial_rescale=b['actual_initial_rescale'], trained_initial_rescale=t['actual_initial_rescale'],
            base_shrink_count=b['fit']['prompt_shrink_count'], trained_shrink_count=t['fit']['prompt_shrink_count']))
    both_encodings_pass = (enc_base['status']==enc_trained['status']=='PASS'
        and len(comparisons)==len(by_id)==14 and sum(c['n_pages'] for c in comparisons)==494
        and all(c['source_prompt_ids_identical'] and c['both_preserve_all_pages']
                and c['base_initial_rescale']==c['trained_initial_rescale']==.25
                and c['base_shrink_count']==c['trained_shrink_count']==0 for c in comparisons))

    dtype_counts = Counter()
    parameters = 0
    for path in sorted(trained.glob('model-*.safetensors')):
        with path.open('rb') as f:
            header_bytes = struct.unpack('<Q', f.read(8))[0]
            header = json.loads(f.read(header_bytes))
        for name, spec in header.items():
            if name == '__metadata__':
                continue
            dtype_counts[spec['dtype']] += 1
            size = 1
            for dim in spec['shape']:
                size *= dim
            parameters += size
    weights_bf16 = dict(dtype_counts)=={'BF16':750} and parameters==8767123696
    acquisition = json.loads((ART/'model_acquisition.json').read_text())
    acquisition_ok = acquisition['status']=='PASS' and len(acquisition['files'])==18
    metadata = json.loads((ART/'model_metadata.json').read_text())
    primary_check_path = Path(__file__).parent/'model_metadata_primary_check.json'
    primary_check = json.loads(primary_check_path.read_text())
    primary_ok = (primary_check['status']=='PASS'
        and primary_check['all_18_file_metadata_identical']
        and primary_check['mirror_metadata_sha256']==sha(ART/'model_metadata.json')
        and primary_check['revision']==acquisition['revision'])
    non_lfs_checks = []
    for spec in metadata['siblings']:
        if '/' in spec['rfilename'] or spec.get('lfs'):
            continue
        path = trained/spec['rfilename']
        data = path.read_bytes()
        git_blob = hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()
        non_lfs_checks.append(dict(file=spec['rfilename'], expected_git_blob=spec['blobId'],
            actual_git_blob=git_blob, passed=git_blob==spec['blobId'] and len(data)==spec['size']))
    metadata_ok = len(non_lfs_checks)==13 and all(c['passed'] for c in non_lfs_checks)
    lfs_specs = {s['rfilename']:s['lfs']['sha256'] for s in metadata['siblings']
                 if '/' not in s['rfilename'] and s.get('lfs')}
    acquired = {Path(r['path']).name:r for r in acquisition['files']}
    # tokenizer.json is also a released LFS object, in addition to four weights.
    lfs_receipt_ok = len(lfs_specs)==5 and all(name in acquired
        and acquired[name]['expected_lfs_sha256']==expected
        and acquired[name]['sha256']==expected for name,expected in lfs_specs.items())
    passed = (not unpermitted_config and not functional_processor_diffs
        and tokenizer_equal and templates_equal and added_equal and processor_templates_equal
        and both_encodings_pass and weights_bf16 and acquisition_ok and metadata_ok
        and lfs_receipt_ok and tensor_check_ok and primary_ok)
    receipt = dict(status='PASS' if passed else 'FAILED', gpu_queries=0, model_requests=0,
        base_model_path=str(base), trained_model_path=str(trained),
        config_byte_identical=sha(base/'config.json')==sha(trained/'config.json'),
        raw_config_differences=config_diffs, architecture_differences=unpermitted_config,
        config_dtype_declaration_exception='Author config declares float32; all 750 checkpoint tensors are BF16. Both engine arms explicitly use bfloat16.',
        tokenizer=dict(base_class=type(base_runner.tokenizer).__name__,
            trained_class=type(trained_runner.tokenizer).__name__,
            full_vocab_identical=tokenizer_equal, full_vocab_entries=len(vocab_base),
            base_vocab_sha256=canonical_sha(vocab_base), trained_vocab_sha256=canonical_sha(vocab_trained),
            added_vocab_identical=added_equal, chat_template_identical=templates_equal),
        processor=dict(base_class=type(base_runner.processor).__name__,
            trained_class=type(trained_runner.processor).__name__,
            chat_template_identical=processor_templates_equal,
            image_processor_differences=processor_diffs,
            functional_image_processor_differences=functional_processor_diffs,
            empirical_default_serialization_differences=[d for d in processor_diffs if d['path'] in empirical_default_keys],
            all_494_pages_and_3_synthetic_shapes_tensors_identical=tensor_check_ok,
            tensor_comparison_receipt=dict(path=str(tensor_path),sha256=sha(tensor_path)),
            base_image_processor=image_base, trained_image_processor=image_trained),
        generation_config_differences=differences(
            json.loads((base/'generation_config.json').read_text()),
            json.loads((trained/'generation_config.json').read_text())),
        small_file_comparison=files, all_14_case_encodings_pass=both_encodings_pass,
        cases=comparisons, total_pages=sum(c['n_pages'] for c in comparisons),
        token_range_base=[min(c['base_source_tokens'] for c in comparisons),max(c['base_source_tokens'] for c in comparisons)],
        token_range_trained=[min(c['trained_source_tokens'] for c in comparisons),max(c['trained_source_tokens'] for c in comparisons)],
        checkpoint_tensor_dtype_counts=dict(dtype_counts), checkpoint_parameters=parameters,
        non_lfs_metadata_git_blob_checks=non_lfs_checks, all_13_non_lfs_metadata_blobs_match=metadata_ok,
        all_5_lfs_receipt_sha256_match=lfs_receipt_ok, lfs_object_count=len(lfs_specs),
        lfs_objects=lfs_specs,
        source_receipts={str(ART/n):sha(ART/n) for n in
            ['author_encoding_check_base.json','author_encoding_check_insight.json',
             'processor_tensor_equivalence.json','model_acquisition.json']},
        acquisition_status=acquisition['status'], acquisition_revision=acquisition['revision'])
    receipt['official_hf_metadata_independent_check'] = dict(
        passed=primary_ok, path=str(primary_check_path),sha256=sha(primary_check_path))
    output=Path(args.output)
    output.write_text(json.dumps(receipt, ensure_ascii=False, sort_keys=True, indent=2)+'\n')
    print(json.dumps(dict(status=receipt['status'], output=str(output), tokenizer_equal=tokenizer_equal,
        image_processor_differences=processor_diffs, raw_config_differences=config_diffs,
        all_14_case_encodings_pass=both_encodings_pass),ensure_ascii=False))
    raise SystemExit(0 if passed else 1)


if __name__=='__main__':
    main()
