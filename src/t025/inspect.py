"""Read fixed historical responses and locally render original PDF evidence."""
from __future__ import annotations
import argparse
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / 'research/results/T021'
ART = Path('/home/yzx/doct/artifacts/T025')


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scrub(value):
    if isinstance(value, dict):
        if value.get('type') == 'image_url':
            url = value['image_url']['url']
            return {'type': 'image_url', 'data_url_sha256': hashlib.sha256(url.encode()).hexdigest()}
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('sample_id')
    p.add_argument('--view', choices=['overview','raw','wire','pdf'], default='overview')
    p.add_argument('--method', choices=['sd','sdp'])
    p.add_argument('--pages', type=int, nargs='+')
    p.add_argument('--render', action='store_true')
    args = p.parse_args()
    case = next(r for r in rows(OLD/'cohort.jsonl') if r['sample_id'] == args.sample_id)
    methods = [args.method] if args.method else ['sd','sdp']
    if args.view == 'pdf':
        import fitz
        path = ROOT/'data/MMLongBench/documents'/case['input']['doc_id']
        with fitz.open(path) as pdf:
            for number in args.pages or case['input'].get('evidence_pages', []):
                if not 1 <= number <= len(pdf):
                    print(json.dumps({'page': number, 'error':'outside original PDF'})); continue
                page = pdf[number-1]
                out = {'sample_id': args.sample_id, 'pdf': str(path), 'pdf_sha256': sha(path),
                       'physical_page': number, 'text': page.get_text()}
                if args.render:
                    target = ART/'renders'/args.sample_id/f'page-{number:04d}-150dpi.png'
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        page.get_pixmap(dpi=150).save(target)
                    out.update(image_path=str(target),image_sha256=sha(target))
                print(json.dumps(out, ensure_ascii=False))
        return
    print(json.dumps({'case':case}, ensure_ascii=False))
    for method in methods:
        result = next(r for r in rows(OLD/f'revision_v2/formal/{method}/results.jsonl') if r['sample_id']==args.sample_id)
        score = next(r for r in rows(OLD/f'revision_v2/formal/{method}/scores.jsonl') if r['sample_id']==args.sample_id)
        trace = json.loads(Path(result['trace_path']).read_text())
        if args.view == 'overview':
            print(json.dumps({'method':method,'score':score['score'],'execution_status':result['execution_status'],
                'extraction':result['final_extraction'],'finish_reason':result.get('final_finish_reason'),
                'predicted_answer':result['predicted_answer'], 'candidates':result['candidates'],
                'qa_inputs':result.get('qa_inputs'), 'trace_path':result['trace_path'],
                'trace_sha256':sha(result['trace_path'])}, ensure_ascii=False))
        elif args.view == 'raw':
            print(json.dumps({'method':method,'events':trace['trace'],
                             'last_navigation_summary_may_be_unused':trace.get('document_summary'),
                             'v2_predicted_answer':result['predicted_answer'],
                             'v2_final_extraction':result['final_extraction']},ensure_ascii=False))
        else:
            for event in rows(OLD/f'formal/{method}/requests.jsonl'):
                if event.get('sample_id')!=args.sample_id or event['event']!='start': continue
                path = Path(event['request_path'])
                body = gzip.decompress(path.read_bytes())
                assert hashlib.sha256(body).hexdigest()==event['request_sha256']
                payload=json.loads(body)
                print(json.dumps({'method':method,'request_id':event['request_id'],
                    'wire_path':str(path),'wire_body_sha256':event['request_sha256'],
                    'stored_wire_sha256':sha(path),'images':event['images'],
                    'payload_without_image_urls':scrub(payload)},ensure_ascii=False))


if __name__ == '__main__':
    main()
