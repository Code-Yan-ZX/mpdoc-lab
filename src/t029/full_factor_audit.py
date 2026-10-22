"""Independent all-job factor text/page/parameter audit over verified wire v2.

The caller verifies physical compressed wires, canonical PNG pixels, journals,
and cache identities. This layer independently reconstructs frozen N/S/C and
O/P/T/A inputs from public resources. It does not rerender all PDF images.
"""
from __future__ import annotations
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import threading
from src.t029.smoke_actual_audit import Auditor, arm_factors, digest, encoded, require, save, parse_navigation, ROOT
from src.t021_revision.response import extract_final


class ReaderConstructionFailure(Exception):
    def __init__(self, decision, original):
        self.decision, self.original = decision, original
        super().__init__(f'{type(original).__name__}: {original}')


class FactorAuditor(Auditor):
    def __init__(self, output):
        super().__init__(Path(output).resolve())
        self.jobs = {}
        self.errors = []
        self.counts = Counter()
        self.lock = threading.RLock()
        self.checked_sources = False
        self.wire_metadata_version = 'messages_without_image_data + sampling_payload; verified by caller'

    def reader(self, public, case, f, raw, finish, candidate, memory):
        """Independent page/text construction, including known failure paths.

        Embedding/PDF length inequality alone is not a failure: reproduce the
        actual O1 prior filter and fail only if its final pages exceed the PDF.
        """
        import numpy as np
        selected, query_summary = parse_navigation(raw, finish, f['N'])
        values = list(selected) if selected or not f['N'] else list(candidate[:9])
        count = self.pdf_count(public['doc_id'])
        if f['O']:
            scores = np.asarray(case['docmemo_colqwen_scores'], dtype=float)
            means = (scores*5.0+1.0)/((scores*5.0+1.0)+((1.0-scores)*5.0+1.0))
            values = sorted((p for p in values if 1 <= p <= len(scores)), key=lambda p:means[p-1], reverse=True)
            requested = sorted(values[:9]); pages = list(requested); indices = list(range(len(requested)))
        else:
            requested = values[:f['cap']] if f['cap'] else values
            seen,indices = set(),[]
            for j,p in enumerate(requested):
                if 1 <= p <= count and p not in seen:seen.add(p);indices.append(j)
            pages = [requested[j] for j in indices]
        summary = (memory.get('doc_summary','') or query_summary) if f['N'] else query_summary
        decision = dict(selected=selected,requested=requested,pages=pages,summary=summary,query_summary=query_summary)
        try:
            invalid = [p for p in pages if not 1 <= p <= count]
            if f['O'] and invalid:
                raise ValueError('Known QA input construction failure: DocMemo O1 '
                                 f'pages outside actual PDF; doc_id={public["doc_id"]!r}; '
                                 f'PDF_page_count={count}; requested_pages={requested!r}; invalid_pages={invalid!r}')
            pdf_path = ROOT/'data/MMLongBench/documents'/public['doc_id']
            if f['T']:
                limit = max(1000,65536//max(len(pages),1))
                texts = [text[:limit] for text in self.original_dm_pdf().extract_page_texts(pdf_path,pages)]
            else:
                text_path = ROOT/'data/MMLongBench/text_doc'/public['doc_id'].replace('.pdf','.txt')
                if text_path.exists():self.frozen(text_path)
                try:
                    data = json.loads(text_path.read_bytes());old = [str(data[int(p)-1]) for p in requested]
                except Exception:old = ['' for _ in requested]
                texts = [old[j] if j<len(old) else '' for j in indices]
            template = (Path(self.config['docmemo_source'])/'prompts/doc_qa_prompt.txt') if f['A'] else self.config['qa_prompt']
            sections = '\n\n'.join(f'--- Page {p} Text ---\n{text}' for p,text in zip(pages,texts) if text.strip())
            prompt = self.frozen(template).read_text().format(QUESTION=public['question'],DOCUMENT_SUMMARY=summary if f['A'] else summary.strip(),
                     RETRIEVED_PAGE_NUMBERS=', '.join(map(str,pages)),PAGE_TEXT=sections)
            return dict(decision,text=prompt,text_lengths=list(map(len,texts)))
        except Exception as exc:
            raise ReaderConstructionFailure(decision,exc) from exc

    def audit_job(self, case, result, trace, logical_records, wire_lookup):
        """Audit one terminal job; caller retains its already verified wire cache.

        ``logical_records`` maps stage to its terminal exposure event.
        ``wire_lookup(physical_request_id)`` returns the v2 metadata with actual
        message strings and ``sha256:<canonicalPNGhash>`` image URLs.
        """
        key = (result['sample_id'], result['replica'], result['arm'])
        try:
            proof = self._audit_job(case, result, trace, logical_records, wire_lookup)
            with self.lock:
                require(key not in self.jobs, 'Duplicate job passed to factor audit')
                self.jobs[key] = proof
                self.counts['logical_jobs'] += 1
                self.counts['logical_calls'] += len(logical_records)
                self.counts['QA_calls'] += 'qa' in logical_records
                self.counts['jobs_with_recorded_error'] += bool(result.get('error'))
                self.counts['failed_terminal_results'] += result['execution_status'] == 'failed'
            return dict(passed=True, job_id=result['job_id'], pages_for_QA=proof['QA_pages'])
        except Exception as exc:
            with self.lock:
                self.errors.append(dict(sample_id=key[0], replica=key[1], arm=key[2], error=repr(exc)))
            return dict(passed=False, job_id=result.get('job_id'), error=repr(exc))

    def _audit_job(self, case, result, trace, records, lookup):
        sid, replica, arm = result['sample_id'], result['replica'], result['arm']
        require(case['sample_id'] == sid and case == self.cases[sid], 'Frozen case identity changed')
        require(arm in case['replica_arms'][str(replica)], 'Job is outside frozen replica arm set')
        f = arm_factors(arm)
        public = {k:case['input'][k] for k in ('doc_id','question')}
        require(result['input'] == public and trace['input'] == public, 'Private annotations entered public generation input')
        require(result['plan_sha256'] == trace['plan_sha256'] == self.ph, 'Actual result plan binding differs')
        require(trace['actual_online_encoder_executed'] is False, 'Fresh query encoder ran')
        seed = self.config['seed_base'] + case['dataset_index'] + replica*self.config['seed_stride']
        gpu = 3-case['gpu_assignment'] if replica == 2 else case['gpu_assignment']
        require(result['seed'] == seed and result['gpu_id'] == gpu
                and result['endpoint'] == self.config['endpoints_by_gpu'][str(gpu)], 'Seed/GPU assignment differs')
        candidate, shown, nav_text, memory = self.navigation(public, case, f)
        require(result['candidate_pages'] == candidate, 'C factor candidate list differs from freeze')
        require(trace['max_pages'] == f['cap'], 'P/bridge cap differs')
        events = trace['trace']
        ce = [event for event in events if event['event'] == 'candidates']
        require(len(ce) == 1 and ce[0]['candidates'] == shown, 'Actual candidate event differs from frozen input')
        require(set(records) <= {'retrieval','qa'} and 'retrieval' in records, 'Missing/unexpected generation stages')
        wire = {}
        for stage, record in records.items():
            require(record['sample_id'] == sid and record['replica'] == replica and record['arm'] == arm,
                    'Logical exposure identity differs')
            require(record['plan_sha256'] == self.ph and record['seed'] == seed
                    and record['gpu_id'] == gpu and record['endpoint'] == result['endpoint'], 'Actual request scope differs')
            actual = lookup(record['physical_request_id'])
            require('messages_without_image_data' in actual and 'sampling_payload' in actual,
                    'Full factor audit requires verified v2 wire metadata')
            require(actual['sampling_payload'] == self.parameters(seed, stage, f), 'Actual model/sampling/token budget differs')
            require(actual['choices'] == (record.get('choices') or []), 'Wire response/record choice differs')
            messages = actual['messages_without_image_data']
            require(len(messages) == 1 and messages[0]['role'] == 'user', 'Unexpected generation message structure')
            content = messages[0]['content']
            if stage == 'retrieval':
                require(isinstance(content, str) and content == nav_text and not record['image_count'],
                        'Actual S/C/N navigation text differs from frozen resources')
            wire[stage] = (record, actual)
        nav_record, nav_actual = wire['retrieval']
        choice = (nav_actual['choices'] or [{}])[0]
        raw = (choice.get('message') or {}).get('content') or ''
        qa_info = wire.get('qa')
        reproduced_failure = None
        try:
            reader = self.reader(public, case, f, raw, choice.get('finish_reason'), candidate, memory)
        except ReaderConstructionFailure as exc:
            require(not qa_info and bool(result.get('error')), 'Independent QA construction failed but actual QA was sent or no error recorded')
            require(str(exc) in result['error'], 'Independent QA construction failure differs from recorded execution failure')
            reader = dict(exc.decision,text_lengths=[])
            reproduced_failure = str(exc)
        if qa_info:
            record, actual = qa_info
            content = actual['messages_without_image_data'][0]['content']
            require(isinstance(content, list) and len(content) == 1+len(reader['pages']), 'QA image count/page count differs')
            require(content[0] == dict(type='text', text=reader['text']), 'Actual T/A/summary QA text differs')
            require(result['pages_for_qa'] == reader['pages'], 'Actual O/P QA page order differs')
            qe = [event for event in events if event['event'] == 'qa_input']
            ie = [event for event in events if event['event'] == 'qa_images']
            require(len(qe) == len(ie) == 1 and qe[0]['pages_for_qa'] == reader['pages']
                    and qe[0]['image_physical_pages'] == reader['pages'], 'Traced QA labels differ')
            require(ie[0]['requested_pages'] == reader['requested'] and ie[0]['pages_for_qa'] == reader['pages'],
                    'Requested/actual QA page filtering differs from O/P')
            provenance = record['image_provenance']
            require(len(provenance) == len(reader['pages']) == record['image_count'], 'Image provenance length differs')
            require(ie[0]['image_sha256'] == [v['original_png_sha256'] for v in provenance], 'Original-image provenance differs')
            for part, image in zip(content[1:], provenance):
                require(part == dict(type='image_url', image_url=dict(url='sha256:'+image['canonical_png_sha256'], detail='high')),
                        'Actual image SHA/order/detail differs from verified provenance')
            qa_choice = (actual['choices'] or [{}])[0]
            qa_raw = (qa_choice.get('message') or {}).get('content') or ''
            require(result['final_extraction'] == extract_final(qa_raw, finish_reason=qa_choice.get('finish_reason')),
                    'Actual QA raw terminal extraction differs')
        else:
            require(result.get('error') or nav_record['status_code'] >= 400, 'Missing QA without recorded execution failure')
        return dict(sample_id=sid,replica=replica,arm=arm,requested_pages=reader['requested'],
                    QA_pages=reader['pages'] if qa_info else [], navigation_request_id=nav_record['physical_request_id'],
                    navigation_request_sha256=nav_record['request_sha256'],
                    QA_request_id=qa_info[0]['physical_request_id'] if qa_info else None,
                    QA_request_sha256=qa_info[0]['request_sha256'] if qa_info else None,
                    missing_QA_with_recorded_failure=not qa_info,
                    independently_reproduced_construction_failure=reproduced_failure)

    def finish(self, destination=None):
        """Publish whole-plan completeness and cross-arm controls atomically."""
        expected = {(case['sample_id'],int(rep),arm) for case in self.cases.values()
                    for rep,arms in case['replica_arms'].items() for arm in arms}
        try:
            require(set(self.jobs) == expected, 'Whole-plan factor audit missing/extra/failed jobs')
            for source in self.freeze['sources']:
                self.frozen(source)
            tia = ['c0n1o1q0','c0n1o1q1','qa_t0i0a1','qa_t0i1a0','qa_t0i1a1','qa_t1i0a0','qa_t1i0a1','qa_t1i1a0']
            cross = Counter()
            for sid in self.cases:
                values = [self.jobs[sid,1,arm] for arm in tia]
                materialized = [value for value in values if value['QA_request_id'] is not None]
                require(len({tuple(v['requested_pages']) for v in values}) == 1
                        and len({tuple(v['QA_pages']) for v in materialized}) <= 1
                        and len({v['navigation_request_id'] for v in values}) == 1,
                        f'TIA changed upstream navigation or chosen pages: {sid}')
                cross['full_TIA_fixed_page_cases'] += 1
                cross['TIA_cases_with_recorded_preQA_failure'] += len(materialized) != len(values)
                native, common = self.jobs[sid,1,'docmemo_native'], self.jobs[sid,1,'c0n1o1q1']
                require(native['navigation_request_sha256'] == common['navigation_request_sha256']
                        and native['navigation_request_id'] == common['navigation_request_id'], f'Native/commonC0 navigation alias differs: {sid}')
                cross['native_commonC0_navigation_alias_cases'] += 1
                if native['QA_request_id'] is None or common['QA_request_id'] is None:
                    cross['native_commonC0_cases_with_recorded_preQA_failure'] += 1
                elif native['QA_pages'] == common['QA_pages']:
                    require(native['QA_request_sha256'] == common['QA_request_sha256']
                            and native['QA_request_id'] == common['QA_request_id'], f'Identical native/common QA not shared: {sid}')
                    cross['native_commonC0_same_QA_alias_cases'] += 1
                else:
                    cross['native_commonC0_original_candidate_fallback_rank_diff_cases'] += 1
            require((self.output/'plan.json').read_bytes() == self.plan_bytes
                    and (self.output/'freeze.json').read_bytes() == self.freeze_bytes, 'Plan/freeze changed during factor audit')
        except Exception as exc:
            self.errors.append(dict(stage='whole_plan_finish',error=repr(exc)))
            cross = locals().get('cross', Counter())
        result = dict(passed=not self.errors,version='T029_all_job_independent_factor_inputs_v1',
                      created_utc=datetime.now(timezone.utc).isoformat(),plan_sha256=self.ph,freeze_sha256=self.fh,
                      source_sha256=digest(Path(__file__).read_bytes()),
                      independent_constructor_source_sha256=digest(Path(__import__('src.t029.smoke_actual_audit',fromlist=['x']).__file__).read_bytes()),
                      expected_logical_jobs=len(expected),checked_logical_jobs=len(self.jobs),counts=dict(self.counts),
                      cross_arm_controls=dict(cross),errors=self.errors,
                      missing_jobs=[dict(sample_id=sid,replica=rep,arm=arm)for sid,rep,arm in sorted(expected-set(self.jobs))],
                      scope=dict(frozen_navigation_text='all logical jobs',QA_text_pages_parameters='every materialized QA request; recorded pre-QA failures retained without claiming a QA input existed',
                                 actual_wire_image_SHA_order='all logical jobs; verified physical metadata supplied by final wire audit',
                                 independent_original_PDF_image_rerender='smoke4 cases only; not claimed for all jobs'),
                      source_resource_bindings_checked=len(self.checked_resources),new_API_calls=0,new_judge_calls=0,
                      answer_correctness_assessed=False,wire_metadata_version=self.wire_metadata_version)
        save(Path(destination) if destination else self.output/'factor_audit.json',result)
        return result
