"""Index existing source reviews alongside the complete 160-case method table.

CPU only. References are observations, never replacement correctness labels.
Run after scripts/t058_complementarity.py; no model, evaluator or training imports.
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "research/results/T058"
JOINT = OUT / "complementarity/joint160.jsonl"
REVIEW_FILES = [
    "research/results/T049/b_vs_a_source_wins.json",
    "research/results/T049/b_vs_a_source_losses.json",
    "research/results/T046/a_c2_discordance_c2wins.json",
    "research/results/T046/a_c2_discordance_awins.json",
    "research/results/T046/source_discordance_review.json",
    "research/results/T046/a_c2_na_source_review.json",
    "research/results/T045/source_review_1.json",
    "research/results/T045/source_review_2.json",
    "research/results/T045/source_review_3.json",
]
NEW_REVIEWS = [
    'research/results/T058/source_failures/batch_root.json',
    'research/results/T058/source_failures/batch_a.json',
    'research/results/T058/source_failures/batch_b.json',
    'research/results/T058/source_failures/historical_repeat_checks.json',
    'research/results/T058/source_failures/historical18.json',
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    cases = [json.loads(line) for line in JOINT.read_text().splitlines()]
    assert len(cases) == 160 and len({c["sample_id"] for c in cases}) == 160
    refs = {}
    inputs = {str(JOINT.relative_to(ROOT)): sha(JOINT)}
    for name in REVIEW_FILES:
        path = ROOT / name
        data = json.loads(path.read_text())
        inputs[name] = sha(path)
        items = data.get("cases_detail", data.get("cases"))
        if not isinstance(items, list):
            raise ValueError("Missing source case list: " + name)
        for item in items:
            sid = item["sample_id"]
            entry = {"file": name, "sample_id": sid}
            # Reuse only explicit observations; retain the original review limits.
            for key in ("source_observation", "source_review", "uncertainty",
                        "interpretation_limit", "source_observation_pages_physical",
                        "source_review_pages_physical"):
                if key in item:
                    entry[key] = item[key]
            refs.setdefault(sid, []).append(entry)
    new_refs = {}
    for name in NEW_REVIEWS:
        path = ROOT / name
        data = json.loads(path.read_text())
        inputs[name] = sha(path)
        for item in data['cases']:
            sid = item['sample_id']
            observation = item.get('source_observation') or item.get('observation') or {}
            if isinstance(observation, dict):
                diagnosis = item.get('narrow_diagnosis') or observation.get('category') or observation.get('facts')
            else:
                diagnosis = item.get('narrow_diagnosis') or observation
            new_refs.setdefault(sid, []).append({'file': name, 'sample_id': sid, 'diagnosis': diagnosis,
                'scope': 'Historical formal160 B run, localized source/trace review; see original limits.'})
    ledger = []
    alerts = {
        "mmlb-0381": "Existing V2 correction changes course quiz reference 6 to 7; original standing labels retained.",
        "mmlb-0329": "Existing V2 correction accepts NA/0/none and fixes evidence scope; original labels retained.",
        "mmlb-0623": "Existing source audit finds both outputs list the same six utilities despite differing standing labels; no regrading.",
        "mmlb-0898": "T022 documented mi_phone.pdf/NYU resource identity anomaly; T058 actual wire agrees with the NYU resource, not phone content.",
        "mmlb-0892": "T022 documented mi_phone.pdf/NYU resource identity anomaly; all readers received NYU material for a phone-button question.",
        "mmlb-0852": "T022 documented dr-vorappt PDF identity anomaly; DocLens additionally exceeded its image cap before answering.",
        "mmlb-0854": "T022 documented dr-vorappt PDF identity anomaly; source is a digital-marketing deck, not the requested emissions material.",
    }
    correction_path = Path('/home/yzx/doct/artifacts/datasets/MMLongBench-Doc-V2/data/corrections/corrections.json')
    correction_index = {}
    for item in json.loads(correction_path.read_text()):
        correction_index.setdefault((item['doc_id'], item['question']), []).append(item)
    matched = []
    for case in cases:
        items = correction_index.get((case['doc_id'], case['question']), [])
        if items:
            matched.append({
                'sample_id': case['sample_id'], 'doc_id': case['doc_id'], 'question': case['question'],
                'doclens_original_score': case['methods']['B_doclens']['score'],
                'corrections': [{'dispute_type': x['dispute_type'], 'manual_question': x.get('manual_question'),
                                 'note': x.get('note')} for x in items],
            })
    v2 = {
        'status': 'descriptive_exact_identity_join_no_regrading',
        'source_repository': 'https://github.com/VectifyAI/MMLongBench-Doc-V2',
        'source_path': str(correction_path), 'source_sha256': sha(correction_path),
        'matched_cases': matched, 'match_count': len(matched),
        'doclens_standing_failures_with_match': sum(r['doclens_original_score'] == 0 for r in matched),
        'dispute_type_counts': dict(Counter(c['dispute_type'] for r in matched for c in r['corrections'])),
        'limits': [
            'Third-party revision, not original dataset authors official erratum or independent gold labels.',
            'Exact doc_id plus original question only; unmatched cases are not certified clean.',
            'Matches are audit leads, not proof that a scored-wrong output is source-correct.',
            'No standing scores, reference answers, denominators or evaluation code changed.',
            'Does not cover additional local PDF resource anomalies such as mi_phone.pdf.',
        ],
    }
    v2_by_id = {r['sample_id']: [x['dispute_type'] for x in r['corrections']] for r in matched}
    for case in cases:
        methods = case["methods"]
        primary = methods["B_doclens"]
        correct = [a for a, result in methods.items() if result["score"] == 1]
        status = ("standing_correct" if primary["score"] == 1 else
                  "known_execution_failure" if primary["execution_failure"] else
                  "valid_final_standing_incorrect")
        ledger.append({
            "sample_id": case["sample_id"], "doc_id": case["doc_id"],
            "pdf_sha256": case["pdf_sha256"], "question": case["question"],
            "doclens_state": status, "standing_correct_methods": correct,
            "doclens_wrong_other_method_correct": primary["score"] == 0 and bool(correct),
            "doclens_wrong_A_or_C2_correct": primary["score"] == 0 and any(
                methods[a]["score"] == 1 for a in ("A_sd", "C2_zero_bm25_fallback")),
            "source_review_references": refs.get(case["sample_id"], []),
            'T058_historical_B_diagnostic_references': new_refs.get(case['sample_id'], []),
            "source_review_presence_is_not_a_root_cause_certificate": True,
            "annotation_or_resource_alert": alerts.get(case["sample_id"]),
            "third_party_v2_correction_types": v2_by_id.get(case['sample_id'], []),
            "unreviewed_causes_remain_unknown": True,
        })
    wrong = [c for c in ledger if c["doclens_state"] != "standing_correct"]
    summary = {
        "status": "complete_descriptive_index", "n": len(ledger),
        "doclens_state_counts": dict(Counter(c["doclens_state"] for c in ledger)),
        "doclens_wrong_other_method_correct": sum(c["doclens_wrong_other_method_correct"] for c in ledger),
        "doclens_wrong_A_or_C2_correct": sum(c["doclens_wrong_A_or_C2_correct"] for c in ledger),
        "all_nine_methods_standing_incorrect": sum(not c["standing_correct_methods"] for c in ledger),
        "cases_with_existing_source_review": sum(bool(c["source_review_references"]) for c in ledger),
        "doclens_wrong_with_existing_source_review": sum(bool(c["source_review_references"]) for c in wrong),
        'doclens_wrong_with_T058_historical_B_diagnostic': sum(bool(c['T058_historical_B_diagnostic_references']) for c in wrong),
        "doclens_wrong_without_existing_source_review_ids": [c["sample_id"] for c in wrong if not c["source_review_references"]],
        "source_files_sha256": inputs,
        "script_sha256": sha(Path(__file__)),
        "third_party_v2_corrections_source_sha256": sha(correction_path),
        "limits": [
            "Every row is mechanically triaged; all48 primary errors have localized source/trace diagnostics, not every PDF page independently audited.",
            "Old reviews concern different contrasts and sometimes only a subset of actual input pages.",
            "Presence of different selected pages does not prove that a needed fact was missing.",
            "Correctness is inherited unchanged from existing standing labels, including flagged conflicts.",
            "New T058 six-case wire/source review is a separate deliverable, not included in old-review coverage counts.",
        ],
        "new_model_calls": 0, "new_judge_calls": 0, "new_training_runs": 0,
    }
    assert len(wrong) == 48
    assert all(c['T058_historical_B_diagnostic_references'] for c in wrong)
    assert sum(c["doclens_wrong_other_method_correct"] for c in ledger) == 22
    failure_types = {
        'mmlb-0208': 'list_prediction_rejected_by_scalar_parser',
        **{f'mmlb-{s}': 'adjudicator_length_malformed_json' for s in ('0332', '0568', '0812')},
        **{f'mmlb-{s}': 'HTTP400_image_count_limit' for s in ('0561', '0852')},
        **{f'mmlb-{s}': 'HTTP400_input_context_limit' for s in ('0875', '0879')},
    }
    failed_ids = {c['sample_id'] for c in wrong if c['doclens_state'] == 'known_execution_failure'}
    assert failed_ids == set(failure_types)
    summary['execution_failure_types_from_reviewed_traces'] = dict(Counter(failure_types.values()))
    lines = ['# T058：原160题中DocLens全部48错例的逐题诊断索引', '',
        '原standing分全部保持0。每例均新读历史B轨迹；来源仅作局部观察/继承旧源审，未完成每个PDF全文认证，不推断已能因果修复。', '',
        '机器表为failure_index160.jsonl；下表的简述须连同所引JSON中的原观察和unknown阅读。', '',
        '| 样本 | 已有终答与状态 | 来源/轨迹最窄诊断 | 详细记录 |', '|---|---|---|---|']
    raw_cases = {c['sample_id']: c for c in cases}
    def cell(value):
        return str(value).replace('|', '\\|').replace('\n', ' ')
    for case in wrong:
        sid = case['sample_id']
        entry = case['T058_historical_B_diagnostic_references'][0]
        primary = raw_cases[sid]['methods']['B_doclens']
        diagnosis = entry.get('diagnosis') or '见该条局部来源观察与unknown，未给唯一内部原因。'
        if sid in failure_types:
            diagnosis = failure_types[sid] + '；' + str(diagnosis)
        flags = case['third_party_v2_correction_types']
        if flags:
            diagnosis = str(diagnosis) + '；另有第三方修订线索：' + ', '.join(flags)
        filename = Path(entry['file']).name
        lines.append(f"| {sid} | {cell(primary['prediction'][:180])} ({case['doclens_state']}) | {cell(diagnosis)} | [{filename}](source_failures/{filename}) |")
    (OUT / 'all48_review.md').write_text('\n'.join(lines) + '\n')
    (OUT / "failure_index160.jsonl").write_text("".join(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n" for c in ledger))
    (OUT / "failure_index_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    (OUT / 'v2_annotation_alerts.json').write_text(json.dumps(v2, ensure_ascii=False, indent=2, sort_keys=True) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k not in ("source_files_sha256", "limits")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
