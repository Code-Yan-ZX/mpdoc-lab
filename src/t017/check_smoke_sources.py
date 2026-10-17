"""Source checks for four frozen smoke-v1 traces; no accuracy judgments."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts')
SELECTED = {(sid, policy) for sid in ('mmlb-0001', 'mmlb-0008') for policy in ('generic', 'constraint')}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def normalized(value):
    return re.sub(r'\s+', ' ', value).strip().lower()


def main():
    path = next(p for p in [ROOT/'research/results/T017/smoke_v1/traces.jsonl',
                           ROOT/'research/results/T017/smoke/traces.jsonl'] if p.exists())
    snapshot = path.read_bytes()
    rows = [json.loads(line) for line in snapshot.splitlines() if line.strip()]
    cases = []
    notes = {
        ('mmlb-0008', 'generic'): dict(
            useful_new_source_pages=[1], irrelevant_to_target_new_pages=[2, 3, 17],
            findings=[
                'The updated 2024-election query is actually passed to candidate_pool and selection; the chosen p1/p2 are then attached to the next grounding call, and p3/p17 to the final call.',
                'New p1 really states the March 2019 recommended citation. It supplies a relevant publication-date check, not a missing 2024 turnout operand.',
                'Grounding statements that the document explicitly excludes 2024, and constraints that the document explicitly states it cannot provide 2024 election data, are not literal claims in the cited original pages. They are temporal inferences, partly already present in A.',
                'The p22 quote describes the displayed demographic table source; the statement All demographic tables overstates what this one page proves.',
                'Final cites new p1 alongside existing p4/p5/p22; revise=false preserves A. Other added pages contribute no cited target fact. The broad no-data conclusion is not an exhaustive full-document absence verification.'],
            quoted_data_fact_check='Final p1 publication date and the p4/p5/p22 source/year quotes correspond to original text. Some statement scopes exceed the narrow quote; no fabricated numeric operand found in the checked final facts.'),
        ('mmlb-0008', 'constraint'): dict(
            useful_new_source_pages=[], irrelevant_to_target_new_pages=[8, 11, 14, 23],
            findings=[
                'Both selections use fallback after length; the query still reaches BM25 and the selection prompt. Fallback pages are actually attached to subsequent image calls.',
                '59 and 48 are visually present in p4 for Democrat and Lean Dem 2018 turnout. New p11 really shows 85% of Democrats say the economic system unfairly favors powerful interests, with September 2018 source.',
                'The true p11 85% fact is irrelevant to the missing 2024-turnout condition. It must not be counted as useful target evidence merely because it is new and grounded.',
                'The final reason says explicitly dated March 2019, but no attached page is the p1 cover. The independently checked cover confirms the date in the PDF; it does not validate the model sourcing that date from this arm original-page inputs.',
                'No supporting_pages or new_page_support are declared; revise=false preserves A. The final facts include the irrelevant p11 statistic and do not establish a new 2024 operand.'],
            quoted_data_fact_check='The checked numeric quotes are real on the cited pages. The new one concerns another metric; publication-date sourcing in the reason is unsupported by the attached page set.'),
        ('mmlb-0001', 'generic'): dict(
            useful_new_source_pages=[], irrelevant_to_target_new_pages=[3, 7, 10],
            condition_context_new_pages=[21],
            findings=[
                'Both query strings reach BM25 and the selection prompt, but both selected pairs come from parser fallback; one finish_reason is stop despite invalid selected-page format, and one is length.',
                'p19 really states 795 foreign-born respondents and a cellphone sampling frame of 1,051 interviews; p20 repeats 1,051 in the cellphone total. These pages were already in A initial_pages.',
                'Added p21 explains weighting of landline/cellphone sampling and representation, but supplies no missing operand for comparing raw sample counts. Added p3 is contents, p7/p10 concern economic views.',
                'The final reason calls p19/p20 part of the newly read pages. This conflicts with the trace: new_pages=[3,7,10,21], initial_pages already include 19/20.',
                'Final declares no support pages and no revision. Its calculation object uses comparison operator >, outside the declared four-arithmetic-operation checker; this is a format/scope limitation, not proof the numeric comparison was wrong.'],
            quoted_data_fact_check='The 795 and 1,051 source facts match original p19/p20. Ellipses and table-label combinations are shortened quotes rather than exact contiguous original sentences. No new operand was acquired.'),
        ('mmlb-0001', 'constraint'): dict(
            useful_new_source_pages=[], irrelevant_to_target_new_pages=[1, 3, 10],
            condition_context_new_pages=[2],
            findings=[
                'First grounding schema is invalid and has no accepted facts, so its query falls back to the original question; first selection also falls back after length. Second grounding has the actual p19/p20 counts; its new query reaches BM25 and selection chooses p1/p2.',
                'New p2 defines Foreign born as born outside the U.S., Puerto Rico, or other U.S. territories. It clarifies terminology but does not change either count or invalidate comparing the two sample groups.',
                'The state claims the baseline incorrectly equates foreign-born with cellphone interviews. A explicitly distinguishes their counts and compares them; no such equation is present in A.',
                'The state claim that comparing the two is invalid is a conceptual inference, not a quoted PDF fact. The question explicitly asks population in the survey; no PDF quote is supplied that forbids comparing these sample counts.',
                'Final preserves A, declares no support/new support pages, and cites only the original p19/p20 facts. The reason that newly read pages confirm numerical values is not demonstrated by a new-page quote. A comparison expression > is outside the arithmetic checker format.'],
            quoted_data_fact_check='p19 foreign-born=795 and p20 cellphone total=1,051 are supported. The p20 quote Total 1,051 under Cellphone Total Interviews column is a constructed label description, not verbatim text, though the table fact is real.')}

    for row in rows:
        key = row['sample_id'], row['policy']
        if key not in SELECTED:
            continue
        pdf_path = ROOT/'data/MMLongBench/documents'/row['doc_id']
        attached = row['final_pages']
        externally_checked = [1] if key == ('mmlb-0008', 'constraint') else []
        with pymupdf.open(pdf_path) as doc:
            texts = {str(p): doc[p-1].get_text() for p in sorted(set(attached+externally_checked))}
        rounds = []
        for index, state in enumerate(row['rounds']):
            query = state['query']
            selection_input = json.loads(state['selection']['prompt'].split('\nInput: ', 1)[1])
            consumer = row['rounds'][index+1]['grounding'] if index+1 < len(row['rounds']) else row['final_call']
            mapping = state['selected_page_read_mapping']
            assert set(state['selected_pages']).issubset(consumer['pages'])
            image_checks = []
            for image in mapping:
                cache = ART/'pagecache/dpi150'/Path(row['doc_id']).stem/f"page_{image['page']:04d}.png"
                cache_sha = digest(cache.read_bytes())
                with pymupdf.open(pdf_path) as doc:
                    source_sha = digest(doc[image['page']-1].get_pixmap(dpi=150).tobytes('png'))
                assert cache_sha == image['sha256'] == source_sha
                image_checks.append(dict(**image, cache_path=str(cache), fresh_original_render_sha256=source_sha))
            assert query == state['candidate_pool']['query'] == selection_input['next_query']
            rounds.append(dict(round=state['round'], query=query,
                query_matches_candidate_and_selection=True,
                query_fallback_to_original=state['query_fallback_to_original'],
                selected_pages=state['selected_pages'], selection_result=state['selection_result'],
                selection_finish_reason=state['selection']['finish_reason'],
                read_pages_after=state['read_pages_after'], actual_consumer_stage=state['selected_page_read_stage'],
                actual_consumer_pages=consumer['pages'], new_page_image_checks=image_checks,
                accepted_state_facts=state['state']['facts'], state_parse_valid=state['state']['parse_valid']))
        final = row['final']
        fact_checks = []
        for fact in final['facts']:
            literal = normalized(fact['quote']) in normalized(texts[str(fact['page'])])
            fact_checks.append(dict(fact=fact, page_was_attached=fact['page'] in attached,
                quote_is_normalized_contiguous_pdf_text=literal,
                literal_matching_limit='False can reflect chart text stored as images, layout, ellipses, or a constructed quote. Human-style inspection findings separately record factual support.'))
        cases.append(dict(sample_id=row['sample_id'], policy=row['policy'], input=row['input'],
            trace_row_sha256=digest(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()),
            source_pdf_sha256=digest(pdf_path.read_bytes()), initial_pages=row['initial_pages'],
            new_pages=row['new_pages'], final_pages=attached, rounds=rounds,
            final_observation=dict(revised=row['revised'], requested_revise=final['requested_revise'],
                supporting_pages=final['supporting_pages'], new_page_support=final['new_page_support'],
                reason=final['reason'], parser_notes=final['parser_notes'],
                calculation_check=final['calculation_check'], checked_facts=fact_checks),
            source_page_text=texts, independently_checked_but_unattached_pages=externally_checked,
            **notes[key], not_an_accuracy_judgment=True))
    assert { (r['sample_id'],r['policy']) for r in cases } == SELECTED
    dest = ROOT/'research/results/T017/smoke_v1_case_checks.json'
    result = dict(scope='Four completed smoke-v1 trajectories from two questions; source/connection checks only',
        source_trace_path_at_read=str(path.relative_to(ROOT)), source_snapshot_bytes=len(snapshot),
        source_snapshot_sha256=digest(snapshot), checked_cases=cases,
        trace_identity_note='Whole log may subsequently append or move to smoke_v1. Individual canonical trace_row_sha256 remains reproducible after rename/appends.',
        visual_transcriptions={'Independents-Report.pdf:4': 'Democrat: 59% voted, 76% registered; Lean Dem: 48% voted, 62% registered. Source Nov. 7-16, 2018.',
            'Independents-Report.pdf:11': 'Democrats: 85% economic system unfairly favors powerful interests; source Sept. 18-24, 2018.'},
        findings='All four preserve A; none has an accepted revision to attribute. Updated queries reach navigation and selected pages reach actual image calls. Some selected pages/facts are irrelevant, one reason mislabels old pages as new, and some model statements overstate cited support. This is not a formal accuracy evaluation.',
        script_sha256=digest(Path(__file__).read_bytes()),
        reproduction='/home/yzx/doct/artifacts/envs/mpdoc/bin/python src/t017/check_smoke_sources.py',
        not_an_accuracy_judgment=True)
    dest.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
    print(f'Saved four source checks to {dest}')


if __name__ == '__main__':
    main()
