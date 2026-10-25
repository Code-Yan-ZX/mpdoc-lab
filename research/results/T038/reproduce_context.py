"""Read-only recount of existing research context; no inference or evaluation."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PATHS = [
    "research/results/T020/repaired_v2/metrics.json",
    "research/results/T020/stage1_mechanism_part1.jsonl",
    "research/results/T020/stage1_mechanism_part2.jsonl",
    "research/results/T037/final_stop_audit.json",
    "research/results/T036/navigation_inventory.json",
    "research/reports/T030_report.md",
]


def read_json(path):
    return json.loads((ROOT / path).read_text())


metrics = read_json(PATHS[0])
reviews_by_id = {}
duplicates = []
# Match the established T020 diagnostics.py precedence: part1 supersedes the
# additional out-of-queue 0327 review in part2. Preserve that fact in the output.
for path in (PATHS[2], PATHS[1]):
    for line in (ROOT / path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row["sample_id"] in reviews_by_id:
            duplicates.append(row["sample_id"])
        reviews_by_id[row["sample_id"]] = row
assert duplicates == ["mmlb-0327"]
reviews = list(reviews_by_id.values())
for row in reviews:
    row["inherited_scores"] = row.get("scores", row.get("scores_inherited"))
repairs = [
    row["sample_id"] for row in reviews
    if row["inherited_scores"]["A"] == 0 and row["inherited_scores"]["O"] == 1
    and row.get("new_facts_explain_O_improvement", row.get("new_missing_facts_used_by_O")) is True
]
stop = read_json(PATHS[3])
inventory = read_json(PATHS[4])
result = {
    "kind": "historical_context_recount_not_new_experiment",
    "T020": {
        "answerable": {arm: metrics["arms"][arm]["answerable"] for arm in ("A", "R", "O")},
        "O_A": metrics["paired"]["O-A"],
        "source_certified_new_fact_repairs": repairs,
        "source_certified_new_fact_repair_count": len(repairs),
        "duplicate_review_ids_part1_precedence": duplicates,
    },
    "T037": {key: stop[key] for key in (
        "status", "current_component_observed", "downstream_physical_starts",
        "training_calls", "formal_qa_effect_measured", "recipe_closed_no_v3",
    )},
    "T036_stats": inventory["stats"],
    "source_sha256": {
        path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in PATHS
    },
}
print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
