"""Freeze T057 public sources/resources and separate standing truth, before HTTP."""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t053.runtime import save, sha
from src.t057.common import ART, OUT
from src.t057.extractor import ExtractorConfig, source_inventory
from src.t021.doclens import DEFAULT_OFFICIAL_ROOT, _source_manifest


def freeze():
    target = OUT / 'plan.json'
    if target.exists(): raise RuntimeError('Plan already frozen; no implicit replacement')
    if (OUT/'generation_requests.jsonl').exists(): raise RuntimeError('Generation already started')
    canonical = Path('/home/yzx/doct/artifacts/files_qwen35_9b.sha256')
    reader_root = Path('/home/yzx/doct/artifacts/models/Qwen3.5-9B')
    files = []
    for line in canonical.read_text().splitlines():
        name, size, expected = line.split()
        path = reader_root / name
        if path.stat().st_size != int(size): raise RuntimeError('Reader size differs')
        files.append(dict(path=str(path), bytes=int(size), sha256=expected))
    save(ART/'reader_verification.json', dict(status='EXPECTED_FROM_EXISTING_CANONICAL_MANIFEST',
         canonical_manifest=str(canonical), canonical_sha256=sha(canonical), model_path=str(reader_root),
         actual_sha_verification_before_load_required=True, files=files))
    python = str(ART/'venv/bin/python')
    deps = str(ART/'extractor_deps')
    def service(model_path, alias, port, memory, length, seq, batch, images, verification):
        return dict(python=python, model_path=model_path, model_alias=alias, port=port, gpu=0,
                    memory=memory, max_model_len=length, max_num_seqs=seq,
                    max_num_batched_tokens=batch, max_images=images,
                    dependencies_path=deps, verification_path=str(ART/verification))
    services = dict(
        extractor=service('/home/yzx/doct/artifacts/models/AgenticOCR-4B', 'agenticocr-4b',
                          8057, .42, 65536, 1, 4096, 32, 'extractor_verification.json'),
        mineru=service('/home/yzx/doct/artifacts/models/MinerU2.5-2509-1.2B', 'mineru-ocr',
                       8058, .14, 16384, 2, 4096, 1, 'mineru_verification.json'),
        reader=service(str(reader_root), 'docmemo-model', 8059, .54, 131072, 8, 2048,
                       256, 'reader_verification.json'))
    services['mineru']['logits_processor'] = 'mineru_vl_utils.logits_processor.vllm_v1_no_repeat_ngram:VllmV1NoRepeatNGramLogitsProcessor'
    extraction = dict(max_tokens=8192, max_rounds=10, max_image_size=2048,
                      max_page_pixels=1024*1024, max_crop_pixels=512*512, seed=None)
    cfg = ExtractorConfig(extractor_endpoint='http://127.0.0.1:8057/v1', extractor_model='agenticocr-4b',
                          mineru_endpoint='http://127.0.0.1:8058/v1', mineru_model='mineru-ocr', **extraction)
    extractor_sources = source_inventory(cfg)
    doclens = _source_manifest(DEFAULT_OFFICIAL_ROOT)
    prep = json.loads((ART/'manifest.json').read_text())
    manifest = {**prep['generated_public_files'], **prep['original_resource_files'],
                **extractor_sources['sources']}
    full_page_images = {}
    for case in (json.loads(line) for line in (ART/'public_cases.jsonl').read_text().splitlines()):
        directory = DEFAULT_OFFICIAL_ROOT/'data/MMLongBenchDoc/documents'/Path(case['input']['doc_id']).stem
        images = sorted(directory.glob('*.jpeg'), key=lambda p:int(p.stem))
        if len(images) != case['total_pages']:
            raise RuntimeError('DocLens full-page image denominator differs: '+str(directory))
        for p in images: full_page_images[str(p)] = sha(p)
    manifest.update(full_page_images)
    for rel, expected in doclens['source_sha256'].items():
        manifest[str(DEFAULT_OFFICIAL_ROOT/rel)] = expected
    manifest[str(DEFAULT_OFFICIAL_ROOT/'OFFICIAL_COMMIT.txt')] = sha(DEFAULT_OFFICIAL_ROOT/'OFFICIAL_COMMIT.txt')
    sources = list((ROOT/'src/t057').glob('*.py')) + list((ROOT/'scripts').glob('t057_*.py'))
    sources += [ROOT/p for p in ('src/t053/runtime.py', 'src/t053/judge.py', 'src/t056/runtime.py',
                'src/t021/doclens.py', 'src/t045/doclens_adapter.py', 'src/t021_revision/response.py',
                'evaluation/evaluate_responses.py', 'research/protocols/T057_agenticocr_pilot.md')]
    sources += [ART/p for p in ('manifest.json', 'selection.json', 'cpu_check.json',
                'extractor_verification.json', 'mineru_verification.json', 'reader_verification.json',
                'environment_cpu_check.json', 'mineru_environment_cpu_check.json',
                'model_acquisition_receipt.json', 'mineru_acquisition_receipt.json')]
    sources += [canonical]
    # Environment receipts bind installed versions; pure Python clients/tool processor
    # and both method checkouts are additionally bound source by source.
    for p in sources: manifest[str(p.resolve(strict=True))] = sha(p)
    if any('/private/' in p for p in manifest): raise RuntimeError('Truth leaked into public manifest')
    for p, expected in manifest.items():
        if sha(p) != expected: raise RuntimeError('Prepared source/resource changed: '+p)
    acquisition = json.loads((ART/'model_acquisition_receipt.json').read_text())
    begun = acquisition['started_unix']
    absolute = begun + 8*3600
    if absolute-time.time() < 3600: raise RuntimeError('Insufficient frozen whole-study budget')
    truth = ART/'private/private_truth.jsonl'
    plan = dict(experiment='T057', arms=['A','B','L'], created_unix=time.time(),
        preparation_started_unix=begun, deadline_unix=absolute, judge_deadline_unix=absolute,
        service_seconds=4*3600, startup_seconds=3600,
        max_generation_requests=16000, max_extraction_http_per_case=1000,
        max_reader_http_per_case=64, limits=dict(judge_http=200),
        public_cases_path=str(ART/'public_cases.jsonl'), cases_path=str(truth),
        worker_python=python, doclens_python='/home/yzx/doct/artifacts/envs/doclens/bin/python',
        services=services, extractor=extraction,
        reader_generation=dict(model='docmemo-model', max_tokens=4096, temperature=.1,
            top_p=.001, repetition_penalty=1.05, n=1, stream=False,
            chat_template_kwargs=dict(enable_thinking=False)),
        doclens=dict(official_root=str(DEFAULT_OFFICIAL_ROOT), phase1_candidate_num=8,
                     phase2_candidate_num=8, temperature=.7),
        evaluator=dict(standing_model='gpt-6-luna', max_tokens=512, temperature=0,
                       add_notanswerable=True, unchanged=True),
        historical_exposure='All benchmark historically exposed; development only',
        formal_distinct_pdfs=24, interface_distinct_pdfs=2, primary_comparison='B-A',
        extractor_sources=extractor_sources, doclens_sources=doclens,
        manifest=manifest, private_manifest={str(truth):sha(truth)})
    save(target, plan)
    save(OUT/'freeze.json', dict(experiment='T057', plan_path=str(target), plan_sha256=sha(target),
         public_manifest_files=len(manifest), private_manifest_files=1, created_unix=time.time(),
         doclens_full_page_jpeg_files=len(full_page_images),
         gpu_started=False, model_calls=0, judge_calls=0, model_weights_verified_again_before_load=True,
         fixed_inputs=dict(public_cases_sha256=sha(ART/'public_cases.jsonl'),
                           selection_sha256=sha(ART/'selection.json'))))
    print(json.dumps(dict(plan=str(target), plan_sha256=sha(target), manifest_files=len(manifest),
                          deadline_unix=absolute)))


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--execute',action='store_true');a=p.parse_args()
    if not a.execute:p.error('Freeze requires explicit --execute')
    freeze()
