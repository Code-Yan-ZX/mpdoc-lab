"""Prepare original evidence packets and audit completed fixed-72 reviews."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'research/results/T021'
OUT = ROOT / 'research/results/T022/diagnostic'
ART = Path('/home/yzx/doct/artifacts/T022/diagnostic')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, indent=2) + '\n'
    if path.exists():
        assert path.read_text() == data, f'Immutable output differs: {path}'
    else:
        path.write_text(data)


def prepare():
    import fitz
    cohort = rows(OLD / 'diagnostic/cohort.jsonl')
    results = {r['sample_id']: r for r in rows(OLD / 'revision_v2/formal/sdp/results.jsonl')}
    scores = {r['sample_id']: r for r in rows(OLD / 'revision_v2/formal/sdp/scores.jsonl')}
    source_paths = [OLD / p for p in ['diagnostic/cohort.jsonl', 'diagnostic/freeze.json',
        'diagnostic/worksheet.jsonl', 'revision_v2/formal/sdp/results.jsonl',
        'revision_v2/formal/sdp/scores.jsonl', 'revision_v2/diagnostic72_revision.jsonl',
        'run_freeze.json']]
    records = []
    docs = {}
    for index, case in enumerate(cohort):
        result, score = results[case['sample_id']], scores[case['sample_id']]
        assert result['input'] == case['input']
        pdf_path = ROOT / 'data/MMLongBench/documents' / case['input']['doc_id']
        if str(pdf_path) not in docs:
            with fitz.open(pdf_path) as pdf:
                text = [page.get_text() for page in pdf]
            text_path = ART / 'pdf_text' / (case['input']['doc_id'] + '.json')
            save(text_path, dict(pdf_path=str(pdf_path), pdf_sha256=sha(pdf_path),
                                 physical_numbering='one_based', pages=text))
            docs[str(pdf_path)] = dict(path=str(pdf_path), sha256=sha(pdf_path),
                page_count=len(text), text_path=str(text_path), text_sha256=sha(text_path))
        trace = json.loads(Path(case['trace_path']).read_text())
        packet = dict(cohort_index=index, case=case, result=result, score=score,
            pdf=docs[str(pdf_path)], trace_path=case['trace_path'], trace_sha256=sha(case['trace_path']),
            candidate_events=[e for e in trace['trace'] if e['event']=='candidates'],
            qa_events=[e for e in trace['trace'] if e['event'] in ('qa_input','qa_images','qa_raw')])
        packet_path = ART / 'packets' / (case['sample_id'] + '.json')
        save(packet_path, packet)
        records.append(dict(sample_id=case['sample_id'], cohort_index=index,
            packet_path=str(packet_path), packet_sha256=sha(packet_path),
            pdf_path=str(pdf_path), pdf_sha256=sha(pdf_path), trace_path=case['trace_path'],
            trace_sha256=sha(case['trace_path'])))
    save(OUT / 'inputs.json', dict(version='T022_diagnostic72_v1', count=len(cohort),
        source_files=[dict(path=str(p),sha256=sha(p)) for p in source_paths],
        docs=list(docs.values()), cases=records))
    print(json.dumps(dict(count=len(records), docs=len(docs), inputs=str(OUT/'inputs.json'))))


def inspect(index):
    case = rows(OLD / 'diagnostic/cohort.jsonl')[index]
    packet = json.loads((ART / 'packets' / (case['sample_id'] + '.json')).read_text())
    print(json.dumps(dict(index=index, input=case['input'],
        score=packet['score']['score'], execution=packet['result']['execution_status'],
        final=packet['result']['predicted_answer'], pdf=packet['pdf'],
        candidate_events=packet['candidate_events'], qa_events=packet['qa_events']), ensure_ascii=False, indent=2))


def audit():
    cohort = rows(OLD/'diagnostic/cohort.jsonl')
    source = json.loads((OUT/'inputs.json').read_text())
    for item in source['source_files']:
        assert sha(item['path']) == item['sha256'], item['path']
    reviews = []
    for name in ['reviews_00_23.jsonl','reviews_24_47.jsonl','reviews_48_71.jsonl']:
        reviews.extend(rows(OUT/name))
    reviews.sort(key=lambda r:r['cohort_index'])
    assert [r['sample_id'] for r in reviews] == [r['sample_id'] for r in cohort]
    for index,(review,case) in enumerate(zip(reviews,cohort)):
        assert review['cohort_index']==index and review['review_status']=='completed'
        assert review['original_evidence'] and review['raw_observations']
        assert review['pdf_sha256']==source['cases'][index]['pdf_sha256']
        assert review['trace_sha256']==source['cases'][index]['trace_sha256']
        assert set(review['stages'])=={'find_pages','select_pages','read_facts','use_evidence'}
        assert all(s['status'] in {'supported','failure','unknown','not_applicable'}
                   and s['reason'] for s in review['stages'].values())
        packet=json.loads(Path(source['cases'][index]['packet_path']).read_text())
        assert review['v2_score']==packet['score']['score']
        assert review['v2_execution_status']==packet['result']['execution_status']
        for evidence in review['original_evidence']:
            assert 1<=evidence['page']<=packet['pdf']['page_count']
            assert evidence['text_or_visual_fact'] and evidence['source_locator']
            assert evidence['verified_by'] in {'pdf_text','rendered_image'}
            if evidence['verified_by']=='rendered_image':
                assert Path(evidence['image_path']).is_file()
    data=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in reviews)
    (OUT/'reviewed72.jsonl').write_text(data)
    summary=dict(count=len(reviews), membership_order_unchanged=True,
        original_membership_sha256=json.loads((OLD/'diagnostic/freeze.json').read_text())['membership_sha256'],
        original_cohort_sha256=sha(OLD/'diagnostic/cohort.jsonl'),
        reviewed72_sha256=sha(OUT/'reviewed72.jsonl'),
        primary_failure_stage=dict(Counter(r['primary_failure_stage'] for r in reviews)),
        execution_status=dict(Counter(r['v2_execution_status'] for r in reviews)),
        strata=dict(Counter(r['diagnostic_stratum'] for r in reviews)),
        stage_failures={stage:sum(r['stages'][stage]['status']=='failure' for r in reviews)
                        for stage in reviews[0]['stages']},
        mechanism_review_only=True, new_generation_requests=0, new_judge_requests=0)
    (OUT/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','inspect','audit'])
    parser.add_argument('--index',type=int)
    args=parser.parse_args()
    if args.action=='prepare':prepare()
    elif args.action=='inspect':inspect(args.index)
    else:audit()
