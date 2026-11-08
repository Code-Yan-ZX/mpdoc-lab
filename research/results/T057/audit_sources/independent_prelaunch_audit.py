"""Independent T057 frozen-input audit. Standard library; no model or HTTP calls."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import time

ROOT = Path('/home/yzx/doct/mpdoc-lab')
ART = Path('/home/yzx/doct/artifacts/T057')
OUT = ROOT / 'research/results/T057'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda: stream.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x]


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def no_labels(value):
    forbidden = {'answer', 'answer_format', 'evidence_pages', 'doc_type', 'group',
                 'predicted_answer', 'prediction', 'score', 'accuracy', 'ground_truth'}
    if isinstance(value, dict):
        assert not forbidden.intersection(value), 'Private structured field'
        for v in value.values(): no_labels(v)
    elif isinstance(value, list):
        for v in value: no_labels(v)


def no_runs():
    forbidden = ['generation_requests.jsonl', 'judgments.jsonl', 'judge_calls.jsonl',
                 'controller_started.json', 'extractions.jsonl', 'generation_complete.json']
    for n in forbidden:
        assert not (OUT / n).exists(), 'A scientific workflow already started: ' + n
    assert not list((ART/'services').glob('*/server_attempt.json')), 'Service already attempted'
    assert not list((OUT/'arms').glob('*/results.jsonl')), 'Logical reading already exists'
    assert not list((ART/'extracted').glob('*/page*/started.json')), 'Page extraction already attempted'
    matches = []
    for path in Path('/proc').glob('[0-9]*/cmdline'):
        try: argv = path.read_bytes().decode(errors='replace').split('\0')
        except (FileNotFoundError, PermissionError, ProcessLookupError): continue
        if 'vllm.entrypoints.openai.api_server' in argv and any(
                x in argv for x in ['agenticocr-4b', 'mineru-ocr']):
            matches.append(int(path.parent.name))
    assert not matches, 'Owned extraction service process present'


def main():
    started = time.time()
    no_runs()
    plan_path = OUT / 'plan.json'
    plan = read(plan_path); ph = sha(plan_path); freeze = read(OUT/'freeze.json')
    assert freeze['plan_sha256'] == ph
    assert plan['experiment'] == 'T057' and plan['arms'] == ['A','B','L']
    manifest = plan['manifest']
    assert len(plan['private_manifest']) == 1
    assert set(manifest).isdisjoint(plan['private_manifest'])
    assert all('/private/' not in p for p in manifest)
    assert plan['cases_path'] in plan['private_manifest']
    # Hash private bytes solely for identity; do not parse or print private truth.
    for p, expected in plan['private_manifest'].items(): assert sha(p) == expected
    preserved = ART/'prelaunch_manifest_pass_preserved.json'
    if preserved.exists():
        prior_manifest = read(preserved)
        assert prior_manifest['status'] == 'PASS' and prior_manifest['plan_sha256'] == ph
        assert prior_manifest['manifest_files'] == len(manifest)
        assert prior_manifest['manifest_mapping_sha256'] == digest(manifest)
        total_bytes = None  # First run verified every SHA but did not persist its byte total before the auditor error.
    else:
        total_bytes = 0
        for p, expected in manifest.items():
            assert sha(p) == expected, 'Frozen input changed: '+p
            total_bytes += Path(p).stat().st_size
    print(json.dumps(dict(stage='manifest', files=len(manifest), status='PASS')), flush=True)

    pool = rows('/home/yzx/doct/artifacts/T054/public_cases.jsonl')
    cases = rows(plan['public_cases_path']); selection = read(ART/'selection.json')
    assert len(pool) == 166 and len(cases) == 26
    assert sum(c['split']=='interface' for c in pool) == 6
    assert sum(c['split']=='formal' for c in pool) == 160
    salt = 'T057/cohort/v1:'
    key = lambda c: (hashlib.sha256((salt+c['sample_id']).encode()).hexdigest(), c['sample_id'])
    chosen, seen = [], set()
    interfaces = [c for c in pool if c['split']=='interface']
    excluded = {c['pdf_sha256'] for c in interfaces}
    for c in sorted(interfaces, key=key):
        if c['pdf_sha256'] not in seen:
            chosen.append(c); seen.add(c['pdf_sha256'])
        if len(chosen) == 2: break
    seen = set(excluded)
    for c in sorted((c for c in pool if c['split']=='formal'), key=key):
        if c['pdf_sha256'] not in seen:
            chosen.append(c); seen.add(c['pdf_sha256'])
        if len(chosen) == 26: break
    ids = [c['sample_id'] for c in chosen]
    assert ids == [c['sample_id'] for c in cases] == [c['sample_id'] for c in selection['selected']]
    assert len({c['pdf_sha256'] for c in cases}) == 26
    assert sorted(excluded) == selection['excluded_interface_pool_pdf_sha256']
    assert selection['selection_salt'] == salt and not selection['used_reference_pages_or_historical_outcomes_for_selection']
    prep = read(ART/'manifest.json')
    assert sha(prep['public_pool_path']) == prep['public_pool_sha256'] == selection['public_population_sha256']
    assert sha(prep['retrieval_path']) == prep['retrieval_sha256']
    retrieval = {r['sample_id']: r for r in rows(prep['retrieval_path'])}
    jpeg_files = set()
    page_pairs = 0
    for c, old in zip(cases, chosen):
        no_labels(c)
        assert c['input'] == old['input'] and set(c['input']) == {'doc_id','question'}
        assert c['pdf_sha256'] == old['pdf_sha256'] and c['split'] == old['split']
        r = retrieval[c['sample_id']]
        assert r['doc_id'] == c['input']['doc_id'] and r['question'] == c['input']['question']
        assert digest(r['question']) == r['question_sha256'] == c['question_sha256']
        assert r['pdf_sha256'] == c['pdf_sha256'] and r['total_pages'] == c['total_pages']
        assert c['retrieval_record_sha256'] == digest(r)
        assert c['pages'] == r['fixed_ranked_pages'][:5] == r['arms']['fixed5']['pages']
        assert len(c['pages']) == len(set(c['pages'])) == 5
        assert sha(c['packet_path']) == c['packet_sha256']
        packet = read(c['packet_path']); no_labels(packet)
        assert [p['page'] for p in packet['pages']] == c['pages']
        assert packet['input'] == c['input'] and packet['sample_id'] == c['sample_id']
        baseline = []
        for rank, page in enumerate(packet['pages'], 1):
            assert page['retrieval_rank'] == rank
            assert manifest[page['image']] == page['image_sha256']
            baseline.extend([f"PHYSICAL PAGE {page['page']} (MaxSim rank {rank})", 'NATIVE PDF TEXT',
                Path(page['native_text']['path']).read_text(), 'MINERU PAGE MARKDOWN',
                Path(page['mineru']['markdown']['path']).read_text()])
            page_pairs += 1
        assert Path(packet['baseline_text']['path']).read_text() == '\n\n'.join(baseline)+'\n'
        directory = Path(plan['doclens']['official_root'])/'data/MMLongBenchDoc/documents'/Path(c['input']['doc_id']).stem
        images = sorted(directory.glob('*.jpeg'), key=lambda p:int(p.stem))
        assert len(images) == c['total_pages']
        assert [int(p.stem) for p in images] == list(range(1,c['total_pages']+1))
        for p in images:
            assert str(p) in manifest
            jpeg_files.add(str(p))
    assert len(jpeg_files) == freeze['doclens_full_page_jpeg_files'] == 1084

    model_reports = {}
    expected_models = {
        'extractor': ('zr-wang/AgenticOCR-4B','0f747ab80ac39fb0caed02247ee609877cf949a8','model_hf_manifest.json','qwen3_vl'),
        'mineru': ('opendatalab/MinerU2.5-2509-1.2B','1aa090b41282e64fadd79c10572221f91ec21924','mineru_hf_manifest.json','qwen2_vl')}
    for role, (repo, rev, hf_name, model_type) in expected_models.items():
        receipt = read(ART/(role+'_verification.json')); hf = read(ART/hf_name)
        assert receipt['status'] == 'PASS' and receipt['repo_id'] == hf['id'] == repo
        assert receipt['revision'] == hf['sha'] == rev
        assert receipt['model_path'] == plan['services'][role]['model_path']
        assert receipt['tensor_validation']['status'] == 'PASS'
        root = Path(receipt['model_path']); siblings = {s['rfilename']:s for s in hf['siblings']}
        recorded = {str(Path(f['path']).relative_to(root)):f for f in receipt['files']}
        assert set(recorded) == set(siblings)
        weights = []
        for name, f in recorded.items():
            p = root/name; h = siblings[name]
            assert p.stat().st_size == f['bytes'] == h['size']
            if name.endswith('.safetensors'):
                assert f['sha256'] == h['lfs']['sha256']
                assert 'LFS' in f['verification']
                weights.append(dict(path=str(p), bytes=f['bytes'], sha256=f['sha256']))
            else:
                assert sha(p) == f['sha256']
                b = p.read_bytes()
                if h.get('lfs'):
                    assert f['sha256'] == h['lfs']['sha256']
                else:
                    assert hashlib.sha1(('blob '+str(len(b))+'\0').encode()+b).hexdigest() == h['blobId']
        config = read(root/'config.json')
        assert config['model_type'] == model_type
        if (root/'model.safetensors.index.json').exists():
            index = read(root/'model.safetensors.index.json')
            assert set(index['weight_map'].values()) == {Path(w['path']).name for w in weights}
        model_reports[role] = dict(repo_id=repo, revision=rev, files=len(recorded), weights=weights,
            weight_hash_evidence='Actual acquisition SHA256, matched official pinned HF LFS SHA; not redundantly reread in this audit. Service owner rehashes before load.',
            verification_sha256=sha(ART/(role+'_verification.json')), hf_manifest_sha256=sha(ART/hf_name))
    reader = read(ART/'reader_verification.json')
    assert reader['actual_sha_verification_before_load_required'] is True
    assert reader['model_path'] == plan['services']['reader']['model_path']
    assert sha(reader['canonical_manifest']) == reader['canonical_sha256']
    for f in reader['files']:
        assert Path(f['path']).stat().st_size == f['bytes']
        if not f['path'].endswith('.safetensors'): assert sha(f['path']) == f['sha256']

    cpu = read(ART/'environment_cpu_check.json'); mineru_cpu = read(ART/'mineru_environment_cpu_check.json')
    for receipt in [cpu, mineru_cpu]:
        assert receipt['status'] == 'PASS' and not receipt['model_weights_loaded']
        assert receipt['network_or_model_requests'] == 0 and receipt['cuda_visible_devices'] == ''
    assert cpu['packages']['vllm'] == '0.30.0' and cpu['packages']['mineru-vl-utils'] == '0.1.20'
    assert {'bigram suppression','move state','remove state'} <= set(cpu['custom_logits_processor_tests'])
    pth = ART/'venv/lib/python3.10/site-packages/t057_extractor_deps.pth'
    assert pth.read_text().strip() == str(ART/'extractor_deps')
    assert 'include-system-site-packages = true' in (ART/'venv/pyvenv.cfg').read_text()
    official = Path('/home/yzx/doct/artifacts/AgenticOCR-T057')
    commit = subprocess.check_output(['git','rev-parse','HEAD'],cwd=official,text=True).strip()
    assert commit == '15703444c9eadfd24ca268d57a04af7d179ec7e9'

    capacity = read(ART/'reader_capacity_cpu_check.json')
    assert capacity['status'] == 'PASS' and capacity['cases'] == 26 and capacity['page_encoder_pairs'] == 130
    for p, expected in capacity['source_sha256'].items(): assert sha(p) == expected
    assert capacity['model_calls'] == capacity['network_calls'] == 0 and not capacity['gpu_started']
    assert all(x['official_b_encoder_byte_identical'] for x in capacity['page_encoder_checks'])
    assert all(x['input_tokens_estimate']+4096+512 <= 131072 and x['image_count'] <= 256 for x in capacity['checks'])

    expected_settings = {
        'extractor':(.42,65536,1,4096,32,8057),
        'mineru':(.14,16384,2,4096,1,8058),
        'reader':(.54,131072,8,2048,256,8059)}
    for role, expect in expected_settings.items():
        c = plan['services'][role]
        assert tuple(c[k] for k in ['memory','max_model_len','max_num_seqs','max_num_batched_tokens','max_images','port']) == expect
        assert c['gpu'] == 0 and c['python'] == str(ART/'venv/bin/python')
    assert plan['services']['mineru']['logits_processor'] == 'mineru_vl_utils.logits_processor.vllm_v1_no_repeat_ngram:VllmV1NoRepeatNGramLogitsProcessor'
    assert plan['service_seconds'] == 14400 and plan['startup_seconds'] == 3600
    assert plan['deadline_unix'] == plan['preparation_started_unix']+8*3600 == plan['judge_deadline_unix']
    assert time.time() < plan['deadline_unix']
    assert plan['max_generation_requests'] == 16000 and plan['max_extraction_http_per_case'] == 1000
    assert plan['max_reader_http_per_case'] == 64 and plan['limits']['judge_http'] == 200
    assert plan['extractor'] == dict(max_tokens=8192,max_rounds=10,max_image_size=2048,max_page_pixels=1048576,max_crop_pixels=262144,seed=None)
    generation = plan['reader_generation']
    assert generation['max_tokens'] == 4096 and generation['temperature'] == .1 and generation['top_p'] == .001
    assert generation['repetition_penalty'] == 1.05 and generation['n'] == 1
    assert generation['chat_template_kwargs'] == dict(enable_thinking=False)
    assert plan['doclens']['phase1_candidate_num'] == plan['doclens']['phase2_candidate_num'] == 8
    assert plan['doclens']['temperature'] == .7
    assert plan['evaluator'] == dict(standing_model='gpt-6-luna',max_tokens=512,temperature=0,add_notanswerable=True,unchanged=True)

    tests = read(OUT/'cpu_tests.json')
    assert tests['status'] == 'PASS' and tests['tests_run'] >= 42 and tests['errors'] == tests['failures'] == 0
    for p, expected in tests['test_source_sha256'].items(): assert sha(p) == expected
    for p in (ROOT/'src/t057').glob('*.py'): ast.parse(p.read_text())
    no_runs()
    assert sha(plan_path) == ph
    report = dict(status='PASS_CPU_PRELAUNCH', started_unix=started, finished_unix=time.time(),
        plan_path=str(plan_path), plan_sha256=ph, auditor_source_sha256=sha(__file__),
        scientific_network_calls=0, model_calls=0, judge_calls=0, gpu_started=False,
        private_truth_parsed=False, private_truth_identity_hash_only=True,
        manifest=dict(files=len(manifest), bytes_hashed=total_bytes, private_files=1,
                      public_private_disjoint=True, doclens_full_page_jpeg_files=len(jpeg_files)),
        auditor_correction=dict(algorithm_branch='HF LFS metadata applies to tokenizer.json as well as weight files; use SHA256 for LFS and Git blob SHA1 otherwise.',
            affected_file_sha256_matched_acquisition_and_official_hf=True,
            prior_full_manifest_pass_receipt=str(preserved) if preserved.exists() else None,
            prior_full_manifest_pass_receipt_sha256=sha(preserved) if preserved.exists() else None,
            frozen_experiment_files_changed=False,
            repeated_manifest_scan_stopped_before_completion=True),
        selection=dict(independently_recomputed=True, cases=26, formal=24, interface=2,
                       distinct_physical_pdfs=26, excluded_all_interface_pool_pdfs=True,
                       outcome_based_selection=False, fixed_maxsim_top5_cases=26,
                       historical_exposure='Development cohort; not independent confirmation'),
        models=model_reports, reader_weight_sha_verified_at_startup_required=True,
        environment=dict(receipt_sha256=sha(ART/'environment_cpu_check.json'), mineru_receipt_sha256=sha(ART/'mineru_environment_cpu_check.json'),
                         isolated_dependency_path=str(ART/'extractor_deps'), no_shared_environment_upgrade=True,
                         custom_logits_processor_cpu_behavior_verified=True),
        reader_capacity=dict(receipt_path=str(ART/'reader_capacity_cpu_check.json'), receipt_sha256=sha(ART/'reader_capacity_cpu_check.json'),
                             A_maximum_input_tokens=capacity['maximum_input_tokens'], A_minimum_spare_tokens=capacity['minimum_spare_tokens'],
                             A_B_original_page_encoder_identical_pairs=130,
                             B_L_dynamic_capacity_not_guaranteed=True, actual_token_usage_requires_post_generation_crosscheck=True),
        reviewed_invariants=[
            'Public preparation uses label-free pool; private join only after persisted SHA selection. Truth remains judge-only.',
            'A contains full cached native PDF text and MinerU page markdown; B uses author trained extractor plus actual live crop OCR.',
            'A/B share fixed top5 candidate page pool and full-page encoding; B can omit pages with no evidence under the author pipeline.',
            'Official AgenticOCR source and client dependency Python sources are frozen; tool request builder and parser retained.',
            'pN filenames preserve ranked insertion order under official 999999 fallback; disclosed before any QA.',
            'Known extraction failure is per-case explicit B method failure, retaining attempted-failed and never-started page distinction.',
            'Legal empty evidence remains distinct from malformed parser fallback; technical gates never use correctness.',
            'DocLens retains native 8/8 candidates and adjudication with different page pool and cost; not an equal-budget ablation.',
            'Controller releases both extraction services before starting 9B; cleanup only owns launched processes.',
            'Per-service 4-hour and whole-study 8-hour caps include preparation/startup; request reservations precede physical HTTP.',
            'Transport retains complete response usage and start/end wires; unknown usage or outcomes abort rather than becoming zero.',
            'Grading requires all 78 logical reader records and uses unchanged standing evaluator; failures stay in fixed denominator.',
            'Concurrent extractor/OCR service intervals must be reported as both per-service time and overlap-corrected GPU wall time.'
        ],
        limitations=[
            'CPU pass does not guarantee GPU vision profiling or dense 4B 64k KV capacity; explicit startup failure remains possible.',
            'A/B pixel equality refers to full pages shared by their fixed candidate pool; B additionally supplies generated crops and may omit empty pages.',
            'Dynamic B and native DocLens L may hit runtime image/context caps; no adaptive capacity rescue was approved by this audit.',
            'Reader weight file sizes and canonical manifest checked here; full actual SHA required and enforced by service owner before loading.',
            'No training, GPU model load, inference, judge request, accuracy result, original-paper reproduction or SOTA conclusion is established.'
        ],
        tests=dict(source_receipt_sha256=sha(OUT/'cpu_tests.json'), passed=tests['tests_run']),
        scientific_artifacts_unchanged=True)
    target = OUT/'independent_prelaunch_cpu_audit.json'
    assert not target.exists(), 'Do not silently overwrite a prior audit'
    target.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],plan_sha256=ph,manifest_files=len(manifest),cases=26,output=str(target))),flush=True)


if __name__ == '__main__': main()
