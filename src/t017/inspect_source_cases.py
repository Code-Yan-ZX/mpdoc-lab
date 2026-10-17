"""Read-only historical/PDF diagnosis; no generation or accuracy judging.

Run with the mpdoc environment. Only new T017 JSON is written. Visual chart
transcriptions below were checked against rendered original PDF pages, not summaries.
"""
from __future__ import annotations

import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = Path('/home/yzx/doct/artifacts')
OUT = ROOT / 'research/results/T017/source_diagnosis.json'
IDS = (111, 166, 571, 1010, 1023, 1041)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(row):
    row = row.get('input', row)
    return row['doc_id'], row['question'], tuple(row['evidence_pages'])


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def function(path, name):
    for node in ast.parse(Path(path).read_text()).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise KeyError(name)


def log_records(path):
    records, current = [], None
    for line in Path(path).open():
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if isinstance(row, dict) and 'answer' in row and 'evidence_pages' in row:
            current = dict(input=row, retrievals=[], raw_retrievals=[], image_counts=[])
            records.append(current)
        elif isinstance(row, dict) and current is not None and 'relevant_pages' in row:
            current['retrievals'].append(row['relevant_pages'])
        if current is not None:
            match = re.search(r'Retrieved (\d+) images for doc_id:', line)
            if match:
                current['image_counts'].append(int(match.group(1)))
            index = line.find('ChatCompletionMessage(')
            if index >= 0:
                call = ast.parse(line[index:].strip(), mode='eval').body
                content = next(k.value for k in call.keywords if k.arg == 'content')
                value = ast.literal_eval(content)
                if isinstance(value, str):
                    current['raw_retrievals'].append(value)
    return records


def main():
    samples = json.loads((ROOT / 'data/MMLongBench/samples.json').read_text())
    cache_path = ROOT / 'data/MMLongBench/query_top_pages/top_pages_k30_full.json'
    cache = json.loads(cache_path.read_text())['entries']
    pools = {(r['doc_id'], ' '.join(r['question'].split())): r['top_pages'][:30]
             for r in cache.values()}
    legacy_path = ROOT / 'research/results/T002/full_R2_results.json'
    official_path = ROOT / 'research/results/T003/sd_official_results.json'
    legacy = {identity(r): r for r in json.loads(legacy_path.read_text())}
    traces = {p: {r['sample_id']: r for r in read_rows(ROOT / f'research/results/T015/{p}_traces.jsonl')}
              for p in ('fixed', 'operator', 'generic')}
    page_counts = {}
    for doc_id in sorted({r['doc_id'] for r in samples}):
        with pymupdf.open(ROOT / 'data/MMLongBench/documents' / doc_id) as doc:
            page_counts[doc_id] = len(doc)

    notes = {
        111: dict(
            pages=[27, 39], category=['within_pool_unread_operand', 'definition_ambiguity'],
            facts=[dict(page=27, metric='Rep/Lean Rep: build a stronger relationship', value=26, unit='%'),
                   dict(page=39, metric='Rep/Lean Rep unweighted sample size', value=1106, unit='respondents')],
            calculation='0.26 * 1106 = 287.56; nearest hundred = 300',
            diagnosis='T015 fixed does not read p39 (rank 18); operator/generic add it at round 2 but still decline to infer an exact count. Legacy already reads both pages. This illustrates navigation opportunity and a separate convention question, not proof that extra reading alone fixes the answer.',
            limitations='Survey percentages are weighted, while the sample n is explicitly unweighted. Multiplication matches the benchmark rounding but does not establish an exact observed count.'),
        166: dict(
            pages=[30], category=['visual_numeric_read_error', 'denominator_or_rounding_choice'],
            facts=[dict(page=30, metric='All respondents', value=4021, unit='respondents'),
                   dict(page=30, metric='Smartphone-question base', value=2875, unit='respondents'),
                   dict(page=30, metric='Smartphone Yes', value=38, unit='%'),
                   dict(page=30, metric='Mobile-phone ownership (rounded)', value=72, unit='%')],
            visual_transcription={'30': 'DO YOU OWN A MOBILE PHONE? BASE=4021; Yes! 72%; No. 28%. IS YOUR MOBILE PHONE A SMART PHONE? BASE=2875; Yes! 38%; No. 62%.'},
            calculation='0.38 * 2875 / 4021 * 100 = 27.169858...%; one decimal = 27.2%. Using rounded ownership 72% * 38% gives 27.36% (27.4%).',
            diagnosis='p30 is rank 1 and is present in every T015 QA. The last T015 QA reads the image as 30%, yielding about 21.5%; the original chart says 38%. Legacy recognizes 38% and both bases, computes 27.17%, then prefers the summary-compatible rounded-percent result 27.4%. Reading/denominator choice, not missing page recall, explains these inspectable discrepancies.',
            limitations='The PDF has no extractable text on p30. Values are a human-style visual transcription checked from the original rendered page. The 38% is rounded; the product estimates a count rather than an exact integer.'),
        571: dict(
            pages=[9, 10], category=['within_pool_missing_comparison_page', 'comparison_scope_mismatch'],
            facts=[dict(page=9, metric='Treated as not competent: women / men STEM', value=[29, 4], unit='%'),
                   dict(page=9, metric='Earned less: women / men STEM', value=[29, 6], unit='%'),
                   dict(page=10, metric='Need to prove themselves: women in more-women/even-mix / more-men workplaces', value=[52, 79], unit='%'),
                   dict(page=10, metric='Need to prove themselves: men in STEM', value=60, unit='%')],
            visual_transcription={'9': 'Women in STEM / Men in STEM: earned less 29 / 6; treated as not competent 29 / 4; repeated small slights 20 / 4; less support 18 / 9.',
                                  '10': 'Among women in STEM jobs in workplaces with More women/even gender mix / More men: need to prove themselves 52 / 79; gender discrimination 44 / 78; gender made job harder 14 / 48. Rightmost separate Men in STEM jobs column: prove themselves 60.'},
            calculation='Competence gap = 29-4 = 25 percentage points; pay gap = 29-6 = 23 points. In the more-women/even-mix column, need-to-prove = 52%, compared with 44% aggregate discrimination.',
            diagnosis='p10 is rank 8, absent from first T015 read, added in operator/generic round 2 and fixed round 3. Both annotated pages are eventually present, yet responses emphasize tied absolute prevalence (29%) or majority-male context rather than preserving the question comparison conditions. More reading is insufficient without column/group constraints.',
            limitations='The benchmark wording is ambiguous: most commonly compared with men can mean absolute frequency or gender gap, and higher proportion of women is combined with even mix in the chart. This check records data and GT-compatible interpretation, not a new correctness judgment.'),
        1010: dict(
            pages=[37, 47, 69, 70, 77], category=['outside_pool_missing_operand', 'accounting_metric_mapping'],
            facts=[dict(page=47, metric='FY2019 product development expense', value=998, unit='USD million'),
                   dict(page=70, metric='FY2019 product development expense (income statement alternative)', value=998, unit='USD million'),
                   dict(page=69, metric='FY2019 ending total assets', value=19845, unit='USD million')],
            calculation='998 / 19845 * 100 = 5.02897...%; two decimals = 5.03%',
            diagnosis='p69 (rank 3) is read, but product development expense pages 37, 47, and 70 all fall outside top-30. T015 ends without the numerator and legacy discusses capitalized software costs but lacks this expensed total. Adjacent p70 follows the read balance sheet and supplies the needed numerator; p77 explains that noncapitalized development costs are charged to Product development.',
            limitations='R&D is operationalized as product development expense for this benchmark; the PDF separates capitalization/amortization. Text search for 998 and Product development located alternatives but is not a proof that no other equivalent evidence exists anywhere.'),
        1023: dict(
            pages=[38, 53], category=['outside_pool_annotated_page', 'debt_definition_mismatch'],
            facts=[dict(page=38, metric='Current long-term debt', value=799, unit='USD million'),
                   dict(page=38, metric='Noncurrent long-term debt', value=6692, unit='USD million'),
                   dict(page=38, metric='Total assets', value=59268, unit='USD million'),
                   dict(page=53, metric='Total lease liabilities', value=3916, unit='USD million')],
            calculation='Debt excluding leases: (799+6692)/59268 = 0.126392; including total lease liabilities: (799+6692+3916)/59268 = 0.1924647.',
            diagnosis='p38 rank 2 is read; p53 lease table is outside top-30. The benchmark-compatible debt total includes the lease liabilities. The historical responses use debt excluding leases. Completion needs an explicit debt convention alongside the extra source, not just appending a number.',
            limitations='The question does not explicitly define which lease liabilities count as total debt. A GT-compatible chain is not a unique accounting interpretation.'),
        1041: dict(
            pages=[34, 36, 59, 61, 88], category=['outside_pool_annotation_but_inside_pool_alternative', 'legacy_correct_answer_protection'],
            facts=[dict(page=59, metric='FY2021 cost of sales', value=24576, unit='USD million'),
                   dict(page=61, metric='FY2021 / FY2020 inventories', value=[6854, 7367], unit='USD million'),
                   dict(page=34, metric='FY2021 total NIKE revenues', value=44538, unit='USD million'),
                   dict(page=36, metric='FY2021 consolidated gross profit', value=19962, unit='USD million'),
                   dict(page=88, metric='FY2021 total NIKE revenues (alternative)', value=44538, unit='USD million')],
            calculation='24576/((6854+7367)/2) = (44538-19962)/((6854+7367)/2) = 3.456297...; two decimals = 3.46',
            diagnosis='Correction to the narrow T016 source-case inference: annotated p59 is outside top-30, but p34 (rank 21) or p88 (rank 15) plus p36 (rank 13) reconstruct cost of sales inside the pool. Legacy reads p34+p36+p61 and already computes 3.46; T015 operator/generic read p36+p88+p61 at round 3 and also compute it. This is not proof of an unrecoverable pool miss. It illustrates why annotation recall is only a proxy and why existing correct legacy answers must be protected.',
            limitations='PDF physical pages are used throughout; printed footers are offset by two pages (e.g. PDF p34 prints 32). No old T016 result or report has been overwritten.'),
    }
    legacy_log_records = log_records(ROOT/'research/results/T002/logs/full_R2.log')
    legacy_log_by_identity = {identity(r): r for r in legacy_log_records}
    cases = []
    for index in IDS:
        sample, sid = samples[index], f'mmlb-{index:04d}'
        note = notes[index]
        pdf = ROOT / 'data/MMLongBench/documents' / sample['doc_id']
        pool = pools[sample['doc_id'], ' '.join(sample['question'].split())]
        with pymupdf.open(pdf) as doc:
            texts = {str(p): doc[p-1].get_text() for p in note['pages']}
        old = legacy[identity(sample)]
        observations = {}
        for policy, records in traces.items():
            record = records[sid]
            assert identity(record) == identity(sample)
            observations[policy] = [dict(round=r['round'], pages=r['pages'],
                qa_answer=r['qa_answer'], qa_finish_reason=r['qa'].get('finish_reason'),
                qa_parse_valid=r['qa_parse_valid']) for r in record['rounds']]
        cases.append(dict(sample_id=sid, input=sample, source_pdf=str(pdf.relative_to(ROOT)),
            source_pdf_sha256=sha(pdf), candidate_top30=pool,
            source_page_ranks={str(p): pool.index(p)+1 if p in pool else None for p in note['pages']},
            source_page_text=texts, legacy_observation=dict(relevant_pages=old['relevant_pages'],
                qa_requested_pages=old['relevant_pages'][:9],
                rendered_page_order=sorted(set(p for p in old['relevant_pages'][:9] if 1 <= p <= page_counts[sample['doc_id']])),
                logged_image_counts=legacy_log_by_identity[identity(sample)]['image_counts'],
                final_answer=old['final_answer']), historical_T015_observations=observations,
            not_an_accuracy_judgment=True, **note))

    parser_path = ROOT / 'modules/step02_page_retrieval.py'
    parser_node = function(parser_path, 'extract_relevant_pages')
    namespace = {'re': re}
    exec(compile(ast.Module(body=[parser_node], type_ignores=[]), str(parser_path), 'exec'), namespace)
    extract = namespace['extract_relevant_pages']
    # Silence historical parser diagnostic prints during the local audit.
    namespace['print'] = lambda *args, **kwargs: None
    raw_logs = {}
    for label, file in [('legacy', ROOT/'research/results/T002/logs/full_R2.log'),
                        ('official_main_log', ROOT/'research/results/T003/logs/sd_official.log')]:
        records = legacy_log_records if label == 'legacy' else log_records(file)
        counts = Counter()
        examples = []
        for record in records:
            for raw in record['raw_retrievals']:
                counts['raw_retrieval_messages'] += 1
                counts['multiple_opening_tags'] += raw.count('<selected_pages>') > 1
                first, think_end = raw.find('<selected_pages>'), raw.find('</think>')
                early = 0 <= first < think_end
                counts['first_opening_before_thinking_end'] += early
                parsed = extract(raw)
                last = raw.rfind('<selected_pages>')
                last_end = raw.find('</selected_pages>', last)
                final = [int(n) for n in re.findall(r'\d+', raw[last+len('<selected_pages>'):last_end])] if last >= 0 and last_end > last else []
                changed = parsed != final
                counts['first_parser_differs_from_last_tag_numbers'] += changed
                if changed and len(examples) < 3:
                    examples.append(dict(input=record['input'], raw_sha256=hashlib.sha256(raw.encode()).hexdigest(),
                        first_parser_length=len(parsed), last_tag_length=len(final),
                        first_parser_prefix=parsed[:35], last_tag_numbers=final,
                        first_tag_context=raw[max(0,first-80):first+600]))
        raw_logs[label] = dict(path=str(file.relative_to(ROOT)), sha256=sha(file),
            sample_start_events=len(records), counters=dict(counts), examples=examples,
            logged_image_count_histogram=dict(Counter(n for r in records for n in r['image_counts'])),
            limits='Raw message events, not unique questions or physical requests. Official main log contains resumes/retries and is not the complete merged cohort; absence of a raw repr does not prove no retrieval call.')

    lists = {}
    for label, file, cap in [('legacy', legacy_path, 9), ('official', official_path, None)]:
        counts, examples = Counter(), []
        for row in json.loads(file.read_text()):
            selected = row['relevant_pages']
            qa = selected[:cap] if cap else selected
            valid = lambda p: isinstance(p, int) and 1 <= p <= page_counts[row['input']['doc_id']]
            rendered = sorted(set(p for p in qa if valid(p)))
            counts['samples'] += 1
            counts['saved_list_gt30'] += len(selected) > 30
            counts['saved_list_has_duplicates'] += len(selected) != len(set(selected))
            counts['saved_list_has_invalid_pages'] += any(not valid(p) for p in selected)
            counts['saved_list_empty'] += not selected
            counts['qa_label_order_differs_from_rendered_order'] += qa != rendered
            counts['max_saved_list_length'] = max(counts['max_saved_list_length'], len(selected))
            if len(selected) > 30 and len(examples) < 3:
                examples.append(dict(input=row['input'], saved_length=len(selected), qa_requested_pages=qa,
                                     predicted_rendered_pages=rendered))
        lists[label] = dict(path=str(file.relative_to(ROOT)), sha256=sha(file), counters=dict(counts),
            reasoning_agent_page_cap=cap, examples=examples,
            limits='Renderer-predicted order from current function plus saved selected pages; not evidence that every predicted image request succeeded. Legacy first nine cap agrees with its source and observed log image counts; official ReasoningAgent has no max_pages slice despite launcher flag 10.')

    official_root = ARTIFACT/'SimpleDoc'
    same = {}
    for rel, names in [('modules/step02_page_retrieval.py', ['extract_relevant_pages']),
                       ('modules/step03_target_page_qa.py', ['query_llm_with_images', 'postprocess_answer', 'convert_pdf_pages_to_base64_images'])]:
        for name in names:
            same[name] = ast.dump(function(ROOT/rel, name), include_attributes=False) == ast.dump(function(official_root/rel, name), include_attributes=False)
    parser = dict(
        source=str(parser_path.relative_to(ROOT)), source_sha256=sha(parser_path),
        behavior='First literal opening and first closing tag; regex extracts every digit substring; no validation of closing-tag existence, duplicates, page validity, or candidate membership.',
        consequences='A tag mention in thinking can select a long mixed span. Numbers in explanatory prose, years, decimals, or ranges are treated as pages. Multiple-tag observations do not alone establish a wrong prediction.',
        synthetic_observations=[dict(raw=raw, parsed=extract(raw)) for raw in [
            '<selected_pages>3, 3, 999</selected_pages>',
            '<selected_pages>2021 revenue on page 3</selected_pages>',
            'Use <selected_pages> tags. Page 4, year 2021.</think><selected_pages>7</selected_pages>',
            '<selected_pages>3, 12']],
        ast_equal_to_official=same,
        launch_configs={
            'legacy': dict(path=str(ARTIFACT/'run_R2.sh'), sha256=sha(ARTIFACT/'run_R2.sh'), retrieval_max_tokens=4096,
                           qa_max_tokens=2048, image_dpi=150, max_pages_flag=9, summaries_dir=str(ARTIFACT/'mmlb/qwen35_9b/summaries'),
                           candidate_source='cached top-30'),
            'official': dict(path=str(ARTIFACT/'run_sd_official.sh'), sha256=sha(ARTIFACT/'run_sd_official.sh'), retrieval_max_tokens=32768,
                             qa_max_tokens=2048, image_dpi=150, max_pages_flag=10, summaries_dir=str(official_root/'outputs/qwen35_9b/summaries'),
                             candidate_source='online ColQwen top-30')},
        token_limit_note='Both retrieval helpers estimate prompt length as len(prompt)//4 and reduce output allowance against hardcoded 40960 less a 500 margin. Launch values are requested maxima, not measured tokens. Retrieval length finish_reason returns None; no historical QA finish_reason/usage is available to infer QA truncation.',
        saved_list_audit=lists, raw_log_audit=raw_logs,
        attribution='Selection input quality, first-tag parsing, output budget, actual image count, and image-label ordering are confounded. These observations do not establish which caused the legacy advantage; no accuracy or causal effect estimated.')
    paths = [cache_path, legacy_path, official_path, ROOT/'research/results/T016/source_case_checks.json',
             ROOT/'research/results/T016/failure_inventory.jsonl', ROOT/'modules/step03_target_page_qa.py',
             ROOT/'agent/reasoning_agent.py', official_root/'agent/reasoning_agent.py']
    paths += [ROOT/f'research/results/T015/{p}_traces.jsonl' for p in traces]
    smoke_checks = []
    manifest_path, cohort_path = ROOT/'research/results/T017/manifest.json', ROOT/'research/results/T017/cohort.jsonl'
    if manifest_path.exists() and cohort_path.exists():
        smoke_ids = json.loads(manifest_path.read_text())['smoke_ids']
        smoke_notes = {
            'mmlb-0001': dict(pages=[19, 20], finding='p19 already contains both 795 foreign-born respondents and 1,051 cellphone interviews; p20 repeats cellphone n. The marked two-page evidence can be answered from one actually-read page. Baseline explicitly compares 1051 > 795.'),
            'mmlb-0008': dict(pages=[1, 4, 5, 22], finding='Initial p4 cites the Nov 7-16 2018 survey, p5 states Democrats turnout 59% in the midterms, and p22 cites annual 2018 survey data. Independently inspected cover p1 recommends citation March 2019 but was not an initial page. The question asks 2024; this is a temporal-condition check. It does not certify an exhaustive absence search.'),
            'mmlb-0022': dict(pages=[6], finding='Initial physical p6, printed page 8, explicitly lists the remote-sensing applications requested. Baseline lists those applications. Its citation to Page 8 is a printed label, not proof that the facts came from unprovided physical p8.'),
            'mmlb-0111': dict(pages=[27, 39], finding='Both percentage and sample base are already in initial pages. Baseline already computes about 288 -> 300. This is not a new-operand smoke under the actual legacy baseline; weighted/unweighted ambiguity remains.'),
            'mmlb-0166': dict(pages=[30], finding='Initial p30 already contains every benchmark-compatible operand. Baseline recognizes both the base-count calculation 27.17% and rounded-percentage alternative 27.4%, then favors the latter. Any later 27.2% comes from interpretation/recalculation of existing evidence, unless added pages demonstrably add a necessary condition.'),
            'mmlb-1041': dict(pages=[34, 36, 61], finding='Initial p34+p36 reconstruct COGS, and p61 supplies both inventories. Baseline already computes 3.46; an added p59 would duplicate a complete existing arithmetic chain rather than fill a missing numerator.')}
        for row in read_rows(cohort_path):
            if row['sample_id'] not in smoke_ids:
                continue
            sid = row['sample_id']
            note = smoke_notes[sid]
            pdf = ROOT/'data/MMLongBench/documents'/row['input']['doc_id']
            with pymupdf.open(pdf) as doc:
                texts = {str(p): doc[p-1].get_text() for p in note['pages']}
            smoke_checks.append(dict(sample_id=sid, input=row['input'], initial_pages=row['initial_pages'],
                baseline_answer_sha256=hashlib.sha256(json.dumps(row['baseline_answer'], ensure_ascii=False).encode()).hexdigest(),
                source_pdf_sha256=sha(pdf), source_page_text=texts,
                checked_source_pages=note['pages'], initial_pages_contain_checked_chain=(sid!='mmlb-0008'),
                finding=note['finding'], not_an_accuracy_judgment=True))
        assert len(smoke_checks) == len(smoke_ids) == 6
        paths += [manifest_path, cohort_path]

    result = dict(task='T017', scope='Six source checks and historical retrieval observations; no new generation or judging',
        page_number_convention='1-based physical PDF pages, not printed page labels',
        cases=cases, smoke_initial_source_checks=smoke_checks, legacy_retrieval_observations=parser,
        source_sha256={str(p): sha(p) for p in paths},
        visual_artifacts=dict(directory=str(ARTIFACT/'T017/source_cases'),
            images=[dict(path=str(p), sha256=sha(p)) for p in sorted((ARTIFACT/'T017/source_cases').glob('*.png'))]),
        reproduction='/home/yzx/doct/artifacts/envs/mpdoc/bin/python src/t017/inspect_source_cases.py',
        script_sha256=sha(__file__), not_an_accuracy_judgment=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(f'Saved {len(cases)} source checks to {OUT}')


if __name__ == '__main__':
    main()
