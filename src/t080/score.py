"""Score exact counts and sourced row errors in the frozen T080 comparison."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import unicodedata

from src.t079.score import as_count, bootstrap, paired, read_records


DEFAULT_ARMS = ("direct", "auto")
EXTRA_KINDS = ("qualified_outside", "unqualified_outside", "unqualified_inside", "unmatched")
LIST_METRICS = ("outside", "qualified_outside", "unqualified_inside", "unmatched", "missed")
INFRASTRUCTURE_STATUSES = {"unresolved", "transport", "transport_error", "error", "not_run"}


def normalize_label(value):
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


def reference(case):
    rows = {}
    aliases = defaultdict(set)
    for row in case["rows"]:
        key = normalize_label(row["id"])
        if not key or key in rows:
            raise ValueError(f"Ambiguous reference row ID in {case['id']}: {row['id']!r}")
        rows[key] = row
        for alias in row.get("aliases") or []:
            aliases[normalize_label(alias)].add(key)
    for key in rows:
        aliases[key].add(key)
    unique_aliases = {name: next(iter(ids)) for name, ids in aliases.items() if name and len(ids) == 1}
    scope = {key for key, row in rows.items() if row["in_scope"]}
    gold = {key for key in scope if rows[key]["qualifies"]}
    if as_count(case["answer"]) != len(gold):
        raise ValueError(f"Gold count and qualifying object IDs disagree for {case['id']}")
    return rows, unique_aliases, scope, gold


def label_set(values, aliases):
    if not isinstance(values, list) or any(not isinstance(value, str) or not value.strip() for value in values):
        return None, None
    keys = [normalize_label(value) for value in values]
    ids = {aliases.get(key, key) for key in keys}
    return ids, len(keys) - len(ids)


def object_errors(observed, duplicate_count, source, gold, answer):
    extras = {kind: [] for kind in EXTRA_KINDS}
    for key in sorted(observed - gold):
        row = source.get(key)
        if row is None:
            kind = "unmatched"
        elif row["in_scope"]:
            kind = "unqualified_inside"
        elif row["qualifies"]:
            kind = "qualified_outside"
        else:
            kind = "unqualified_outside"
        extras[kind].append(key)
    return {
        "exact": observed == gold,
        "observed": sorted(observed),
        "missed": sorted(gold - observed),
        "extra_by_source": extras,
        "outside": len(extras["qualified_outside"]) + len(extras["unqualified_outside"]),
        "qualified_outside": len(extras["qualified_outside"]),
        "unqualified_inside": len(extras["unqualified_inside"]),
        "unmatched": len(extras["unmatched"]),
        "duplicates": duplicate_count,
        "answer_matches_list": answer == len(observed),
    }


def scope_errors(observed, scope):
    return {
        "exact": observed == scope,
        "true_positive": len(observed & scope),
        "missed": sorted(scope - observed),
        "extra": sorted(observed - scope),
    }


def score_case(case, responses, arms):
    source, aliases, scope, gold = reference(case)
    result = {
        "id": case["id"],
        "document": case["pdf_sha256"],
        "scope_kind": case["scope_kind"],
        "gold": case["answer"],
        "candidate_coverage": set(case["scope"]["pages"]) <= set(case["pages"]),
        "correct": {},
        "arms": {},
    }
    for arm in arms:
        response = responses.get((case["id"], arm), {})
        answer = as_count(response.get("answer"))
        status = response.get("status", "ok" if response else "not_run")
        unresolved = status in INFRASTRUCTURE_STATUSES or (
            status == "http_error" and response.get("http_status") in {408, 429, 500, 502, 503, 504}
        )
        result["correct"][arm] = None if unresolved else answer == case["answer"]
        labels, duplicates = label_set(response.get("included_ids"), aliases)
        area, _ = label_set(response.get("scope_ids"), aliases)
        errors = None if labels is None or unresolved else object_errors(labels, duplicates, source, gold, answer)
        result["arms"][arm] = {
            "answer": answer,
            "status": "invalid_answer" if status == "ok" and answer is None else status,
            "usage": response.get("usage") or {},
            "objects": errors,
            "scope": None if area is None or unresolved else scope_errors(area, scope),
        }
    return result


def summarize_arm(rows, arm):
    flags = [row["correct"][arm] for row in rows]
    details = [row["arms"][arm] for row in rows]
    objects = [item["objects"] for item in details if item["objects"] is not None]
    scope = [item["scope"] for item in details if item["scope"] is not None]
    correct = sum(flag is True for flag in flags)
    unresolved = flags.count(None)
    usage_keys = ("prompt_tokens", "completion_tokens", "total_tokens")
    usage = {key: [as_count(item["usage"].get(key)) for item in details] for key in usage_keys}
    return {
        "n": len(rows), "correct": correct, "wrong": len(rows) - correct - unresolved, "unresolved": unresolved,
        "accuracy_fixed_bounds": [correct / len(rows), (correct + unresolved) / len(rows)] if rows else None,
        "statuses": dict(Counter(item["status"] for item in details)),
        "usage": {key: {"total": sum(value for value in values if value is not None), "missing": values.count(None)}
                  for key, values in usage.items()},
        "objects": {
            "complete_lists": len(objects),
            "exact_sets": sum(item["exact"] for item in objects),
            "lists_with_outside": sum(item["outside"] > 0 for item in objects),
            "outside": sum(item["outside"] for item in objects),
            "qualified_outside": sum(item["qualified_outside"] for item in objects),
            "unqualified_outside": sum(len(item["extra_by_source"]["unqualified_outside"]) for item in objects),
            "unqualified_inside": sum(item["unqualified_inside"] for item in objects),
            "unmatched": sum(item["unmatched"] for item in objects),
            "missed": sum(len(item["missed"]) for item in objects),
            "duplicates": sum(item["duplicates"] for item in objects),
            "answer_matches_list": sum(item["answer_matches_list"] for item in objects),
        },
        "scope": {
            "complete_lists": len(scope),
            "exact_sets": sum(item["exact"] for item in scope),
            "matched": sum(item["true_positive"] for item in scope),
            "missed": sum(len(item["missed"]) for item in scope),
            "extra": sum(len(item["extra"]) for item in scope),
        },
    }


def object_pairs(rows, arm, baseline):
    pairs = []
    for row in rows:
        old, new = (row["arms"][name]["objects"] for name in (baseline, arm))
        if old is not None and new is not None:
            pairs.append((row["document"], old, new))
    baselines = [old for _, old, _ in pairs]
    observations = [new for _, _, new in pairs]
    totals = {}
    for metric in LIST_METRICS:
        old = [len(item[metric]) if metric == "missed" else item[metric] for item in baselines]
        new = [len(item[metric]) if metric == "missed" else item[metric] for item in observations]
        changes = [before - after for before, after in zip(old, new, strict=True)]
        interval = bootstrap(changes, [document for document, _, _ in pairs])
        totals[metric] = {
            "baseline": sum(old), "arm": sum(new), "reduction": sum(changes),
            "case_improved": sum(change > 0 for change in changes),
            "case_worse": sum(change < 0 for change in changes),
            "bootstrap_95_rows_per_pdf": None if interval is None else [bound / 100 for bound in interval],
        }
    return {"paired_lists": len(pairs), "expected": len(rows), "totals": totals}


def summarize(rows, arms):
    contrasts = [(arm, "direct") for arm in arms if arm != "direct"]
    if "direct_packet" in arms:
        contrasts.append(("auto", "direct_packet"))
    return {
        "n": len(rows),
        "arms": {arm: summarize_arm(rows, arm) for arm in arms},
        "paired": {
            f"{arm}_vs_{baseline}": {"exact": paired(rows, arm, baseline), "objects": object_pairs(rows, arm, baseline)}
            for arm, baseline in contrasts
        },
    }


def score(cases, responses, arms=DEFAULT_ARMS):
    arms = tuple(arms)
    keys = {case["id"] for case in cases}
    if not cases or len(keys) != len(cases) or len({case["pdf_sha256"] for case in cases}) != len(cases):
        raise ValueError("Expected a nonempty cohort with exactly one case per PDF")
    if not {"direct", "auto"} <= set(arms) or len(set(arms)) != len(arms):
        raise ValueError("Expected distinct direct and auto arms")
    indexed = {}
    for response in responses:
        key = response["id"], response["arm"]
        if key in indexed or key[0] not in keys or key[1] not in arms:
            raise ValueError(f"Unknown or duplicate response: {key!r}")
        indexed[key] = response
    rows = [score_case(case, indexed, arms) for case in cases]
    by_kind = defaultdict(list)
    for row in rows:
        by_kind[row["scope_kind"]].append(row)
    return {
        "overall": summarize(rows, arms),
        "by_scope_kind": {kind: summarize(group, arms) for kind, group in sorted(by_kind.items())},
        "candidate_coverage": sum(row["candidate_coverage"] for row in rows),
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("plan", "responses", "output"):
        parser.add_argument(argument, type=Path)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    result = score(plan["cases"], read_records(args.responses), plan["arms"])
    result["input_sha256"] = {str(path): sha256(path.read_bytes()).hexdigest() for path in (args.plan, args.responses)}
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
