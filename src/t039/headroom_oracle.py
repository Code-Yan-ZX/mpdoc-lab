"""Bind independent source judgments and replay original positive support pages.

This is a structural merger, never a QA judge or an automatic source labeler.
Private witnesses remain in artifacts; only identity/count/hash metadata is
written to the repository. A disagreement is neutral, never consensus repair.
"""
from __future__ import annotations

from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

from src.t039.headroom_prepare import value_sha256

ROOT = Path(__file__).resolve().parents[2]
ART = Path('/home/yzx/doct/artifacts/T039/headroom')
OUT = ROOT / 'research/results/T039/headroom'
REVIEWERS = ('external_data', 'runtime_runner')
REQUIRED = ('question_single_value_unique', 'positive_set_supports_target',
    'native_answer_compatible', 'units_scale_sign_scope_verified',
    'full_source_context_sufficient', 'physical_page_provenance_checked', 'full_pages_checked')
INDEPENDENCE = dict(own_review_only=True, baseline_rankings_seen=False,
    qa_predictions_seen=False, native_GT_allowed_and_previously_exposed=True)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def rows(path):
    return [json.loads(s) for s in Path(path).read_text().splitlines() if s]


def save(path, value, lines=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = ('\n'.join(json.dumps(x, ensure_ascii=False, sort_keys=True) for x in value)
            if lines else json.dumps(value, ensure_ascii=False, indent=2)) + '\n'
    if path.exists():
        if path.read_text() != body:
            raise ValueError('Existing source mapping artifact differs; never overwrite')
        return
    with path.open('x') as f:
        f.write(body)


def unix(value):
    dt = datetime.fromisoformat(value.replace('Z', '+00:00'))
    if dt.tzinfo is None:
        raise ValueError('Source review timestamps require timezone')
    return dt.timestamp()


def eligible_support(review, case, study):
    """Validate schema and derive eligibility from explicit tri-state strings."""
    if any(review.get(k) != case[k] for k in ('sample_id', 'pdf_sha256', 'question_sha256')):
        raise ValueError('Source review identity differs from selected case')
    if review.get('schema_version') != 1 or review.get('reviewer_id') not in REVIEWERS:
        raise ValueError('Unknown source reviewer/schema')
    if review.get('review_session_id') != review['reviewer_id'] + ':T039:headroom_positive_v1':
        raise ValueError('Source session identity differs')
    judgments = review.get('judgments', {})
    if any(judgments.get(k) not in ('yes', 'no', 'unknown') for k in REQUIRED):
        raise ValueError('Require explicit yes/no/unknown source judgments')
    if any(review.get('independence', {}).get(k) is not v for k, v in INDEPENDENCE.items()):
        raise ValueError('Source independence declarations missing or inconsistent')
    begin, end = unix(review['review_started_at_utc']), unix(review['review_completed_at_utc'])
    if end < begin or begin < study['started_unix']:
        raise ValueError('Invalid new source-review clock')
    pages = review.get('support_pages')
    if (not isinstance(pages, list) or len(pages) != len(set(pages)) or
            any(type(p) is not int or not 1 <= p <= case['total_pages'] for p in pages)):
        raise ValueError('Invalid physical support page IDs')
    viewed = review.get('viewed_pages')
    if not isinstance(viewed, list):
        raise ValueError('Source viewing record absent')
    unique = {v['page_id'] for v in viewed}
    if len(unique) != len(viewed) or any(p not in unique for p in pages):
        raise ValueError('Support is unviewed or viewed page records repeat')
    reasons = []
    if any(judgments[k] != 'yes' for k in REQUIRED):
        reasons.append('source_judgment_unresolved')
    if not pages or len(pages) > min(8, case['total_pages']):
        reasons.append('missing_or_oversize_support')
    if len(unique) > 12 or end - begin > 600 or end > study['source_mapping_deadline_unix']:
        reasons.append('source_review_budget_exceeded')
    if not isinstance(review.get('source_witness'), str) or not review['source_witness'].strip():
        reasons.append('source_witness_missing')
    return dict(eligible=not reasons, reasons=reasons, support_pages=sorted(pages),
                new_review_wall_seconds=end-begin, viewed_pages=len(unique))


def agree_support(left, right):
    if not left['eligible'] or not right['eligible']:
        return None
    return left['support_pages'] if left['support_pages'] == right['support_pages'] else None


def check_views(review, case, bindings):
    """Check new render bytes and prove reuse belongs to this reviewer's record."""
    for view in review['viewed_pages']:
        page = view.get('page_id')
        if (type(page) is not int or not 1 <= page <= case['total_pages'] or
                view.get('pdf_sha256') != case['pdf_sha256']):
            raise ValueError('Viewed page physical identity differs')
        path = Path(view['render_path']).resolve()
        if sha(path) != view['render_sha256']:
            raise ValueError('Viewed render changed')
        bindings[str(path)] = view['render_sha256']
        if view.get('view_mode') == 'new':
            continue
        if view.get('view_mode') != 'reused':
            raise ValueError('Viewing requires explicit new/reused classification')
        prior = Path(view['reused_review_path']).resolve()
        if prior.parent != Path('/home/yzx/doct/artifacts/T039/reviews') or prior.name not in {
                f"{review['reviewer_id']}.batch{i:02d}.jsonl" for i in range(1, 5)}:
            raise ValueError('Reuse must be from the same reviewer frozen batch01-04')
        if sha(prior) != view['reused_review_sha256']:
            raise ValueError('Reused source record changed')
        bindings[str(prior)] = view['reused_review_sha256']
        matches = [r for r in rows(prior) if r['candidate_id'] == view['reused_candidate_id']]
        if len(matches) != 1 or matches[0]['reviewer_id'] != review['reviewer_id']:
            raise ValueError('Reused source judgment identity absent')
        if not any(v['page_id'] == page and v['pdf_sha256'] == case['pdf_sha256'] and
                   v['render_sha256'] == view['render_sha256'] for v in matches[0]['viewed_pages']):
            raise ValueError('Page was not actually viewed in the cited prior record')


def main():
    import fitz
    started = time.time()
    study_path = OUT / 'study_start.json'
    study = json.loads(study_path.read_text())
    if time.time() >= study['deadline_unix'] or sha(study['protocol_path']) != study['protocol_sha256']:
        raise ValueError('Headroom deadline passed or frozen protocol changed')
    selection_path = OUT / 'selection_receipt.json'
    selection = json.loads(selection_path.read_text())
    manifest_path = ART / 'source_packet_manifest.jsonl'
    if sha(manifest_path) != selection['artifacts'][str(manifest_path)]:
        raise ValueError('Source manifest differs from the one-time fixed48 selection')
    manifest = rows(manifest_path)
    if len(manifest) != 48 or len({x['sample_id'] for x in manifest}) != 48:
        raise ValueError('Source merger requires fixed48 distinct selected cases')
    paths = {rid: ART / 'oracle_reviews' / (rid + '.jsonl') for rid in REVIEWERS}
    reviews = {rid: rows(p) for rid, p in paths.items()}
    ids = [x['sample_id'] for x in manifest]
    if ids != selection['selected_sample_ids']:
        raise ValueError('Source manifest no longer follows fixed48 selected identity/order')
    if any([r['sample_id'] for r in reviews[rid]] != ids for rid in REVIEWERS):
        raise ValueError('Both independent reviews must retain exact48 manifest order')
    bindings = {str(p): sha(p) for p in [study_path, selection_path, manifest_path,
        ART / 'oracle_review_schema.json', *paths.values(),
        *[ART / 'oracle_reviews' / (rid + '.receipt.json') for rid in REVIEWERS]]}
    mapped, meta, replay = [], [], []
    for index, entry in enumerate(manifest):
        pp = Path(entry['packet_path'])
        if sha(pp) != entry['packet_sha256']:
            raise ValueError('Source packet changed')
        bindings[str(pp)] = entry['packet_sha256']
        packet = json.loads(pp.read_text())
        case, label = packet['case'], packet['native_label']
        if value_sha256(label) != packet['native_label_sha256']:
            raise ValueError('Native label packet binding differs')
        rr = [reviews[rid][index] for rid in REVIEWERS]
        assessment = []
        for review in rr:
            if (review['source_packet_sha256'] != entry['packet_sha256'] or
                    review['native_answer_sha256'] != label['answer_sha256']):
                raise ValueError('Source review target/native GT binding differs')
            assessment.append(eligible_support(review, case, study))
            check_views(review, case, bindings)
        support = agree_support(*assessment)
        identity = {k: case[k] for k in ('sample_id', 'pdf_sha256', 'question_sha256')}
        reasons = sorted({r for a in assessment for r in a['reasons']})
        if support is None and not reasons:
            reasons = ['independent_support_set_disagreement']
        status = 'SOURCE_CERTIFIED' if support is not None else 'UNRESOLVED_NEUTRAL_CONTROL'
        certificate = dict(**identity, status=status, support_pages=support,
            reviewer_ids=list(REVIEWERS), review_record_sha256=[value_sha256(r) for r in rr],
            source_packet_sha256=entry['packet_sha256'], reasons=reasons)
        if support is not None:
            pdf = Path(case['pdf_path'])
            if sha(pdf) != case['pdf_sha256']:
                raise ValueError('Original PDF changed before ROOT replay')
            with fitz.open(pdf) as document:
                if len(document) != case['total_pages']:
                    raise ValueError('Original PDF physical count differs')
                for page in support:
                    png = document[page-1].get_pixmap(dpi=150, colorspace=fitz.csRGB, alpha=False).tobytes('png')
                    digest = hashlib.sha256(png).hexdigest()
                    if any(next(v for v in r['viewed_pages'] if v['page_id'] == page)['render_sha256'] != digest for r in rr):
                        raise ValueError('ROOT original page replay differs from source viewers')
                    replay.append(dict(sample_id=case['sample_id'], pdf_sha256=case['pdf_sha256'],
                                       page=page, original_render_sha256=digest))
            if sha(pdf) != case['pdf_sha256']:
                raise ValueError('Original PDF changed during replay')
            bindings[str(pdf)] = case['pdf_sha256']
        cp = ART / 'oracle_certificates' / (case['sample_id'] + '.json')
        save(cp, certificate)
        row = dict(**identity, status=status, source_certificate_path=str(cp))
        if support is not None:
            row.update(certification_level='complete_support_set', support_pages=support,
                       reviewer_ids=list(REVIEWERS), certification_receipt_sha256=sha(cp))
        else:
            row.update(reason=';'.join(reasons), source_review_receipt_sha256=sha(cp))
        mapped.append(row)
        meta.append(dict(**identity, status=status, support_pages=support, reasons=reasons,
                         source_certificate_sha256=sha(cp), review_cost=assessment))
    mapping_path = ART / 'oracle_mapping.jsonl'
    if time.time() >= study['deadline_unix']:
        raise ValueError('Headroom deadline passed during original source replay')
    save(mapping_path, mapped, lines=True)
    c = sum(x['status'] == 'SOURCE_CERTIFIED' for x in mapped)
    save(OUT / 'oracle_mapping_receipt.json', dict(experiment='T039_HEADROOM',
        kind='dual_source_positive_mapping_with_ROOT_original_replay',
        started_unix=started, ended_unix=time.time(), formal_cases=48,
        source_certified_cases=c, unresolved_neutral_cases=48-c,
        encoder_necessary_condition_passed=c>=4, mapping_path=str(mapping_path),
        mapping_sha256=sha(mapping_path), input_sha256=bindings,
        source_sha256={str(Path(__file__).resolve()): sha(__file__)},
        cases=meta, original_render_replay=replay, actual_model_calls=0))
    print(json.dumps(dict(source_certified_cases=c, unresolved_neutral_cases=48-c,
                          source_support_replay_pages=len(replay))))


if __name__ == '__main__':
    main()
