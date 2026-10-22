"""Standalone post-freeze T024 statistics and ledger recomputation.

This module is not part of the generation source manifest and is never imported
by a generation or judge worker. It reads saved artifacts and makes zero model
or network requests. Statistical formulas are implemented here independently
of src.t024.grade.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import random

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T024"
ARMS = ("cached", "online")
EVALUATOR_SHA256 = "f1e11bc772ae031dbdef20325904b2442527747671d247dd9b532e909cd7ce21"


def rows(path):
    return ([json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
            if Path(path).exists() else [])


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def quantile(sorted_values, probability):
    at = (len(sorted_values) - 1) * probability
    lower, upper = math.floor(at), math.ceil(at)
    return (sorted_values[lower]
            + (sorted_values[upper] - sorted_values[lower]) * (at - lower))


def contrast(ids, cases, values):
    """Cached minus online, exact paired test and whole-document bootstrap."""
    delta_by_case = {sid: values["cached"][sid] - values["online"][sid] for sid in ids}
    wins = [sid for sid in ids if delta_by_case[sid] == 1]
    losses = [sid for sid in ids if delta_by_case[sid] == -1]
    discordant, count = len(wins) + len(losses), len(ids)
    p_value = (min(1.0, float(Fraction(2 * sum(math.comb(discordant, i)
                                             for i in range(min(len(wins), len(losses)) + 1)),
                                     2 ** discordant))) if count and discordant else
               1.0 if count else None)
    document_deltas = {}
    for sid in ids:
        document_deltas.setdefault(cases[sid]["input"]["doc_id"], []).append(delta_by_case[sid])
    confidence = None
    if count:
        documents = list(document_deltas.values())
        rng, bootstrap_values = random.Random(20261024), []
        for repetition in range(20000):
            total_difference = total_cases = 0
            for draw in range(len(documents)):
                selected = documents[rng.randrange(len(documents))]
                total_difference += sum(selected)
                total_cases += len(selected)
            bootstrap_values.append(total_difference / total_cases)
        bootstrap_values.sort()
        confidence = [quantile(bootstrap_values, probability) for probability in (.025, .975)]
    difference = sum(delta_by_case.values()) / count if count else None
    return dict(expected_n=count, complete_pairs=count, complete=True,
                wins=len(wins), losses=len(losses), ties=count-len(wins)-len(losses),
                win_ids=wins, loss_ids=losses, delta=difference,
                delta_bounds=[difference, difference] if count else None,
                exact_mcnemar_p=p_value, document_cluster_bootstrap95=confidence,
                document_clusters=len(document_deltas), bootstrap_repetitions=20000,
                bootstrap_seed=20261024)


class Review:
    def __init__(self, output):
        self.output, self.errors, self.assertions = output, [], 0

    def check(self, condition, label):
        self.assertions += 1
        if not condition:
            self.errors.append(label)
        return bool(condition)

    def close(self, first, second, label):
        """Permit only rounding error when two independent sums use floats."""
        if isinstance(first, float) or isinstance(second, float):
            condition = (isinstance(first, (int, float)) and isinstance(second, (int, float))
                         and math.isclose(first, second, rel_tol=1e-12, abs_tol=1e-12))
        else:
            condition = first == second
        self.check(condition, label)

    def run(self):
        plan_path = self.output / "plan.json"
        plan = json.loads(plan_path.read_text())
        plan_hash = sha(plan_path)
        frozen = json.loads((self.output / "freeze.json").read_text())
        metrics = json.loads((self.output / "metrics.json").read_text())
        self.check(frozen["plan_sha256"] == plan_hash == metrics["plan_sha256"], "same frozen plan")
        self.check(sha(ROOT / "evaluation/evaluate_responses.py") == EVALUATOR_SHA256,
                   "standing evaluator unchanged")
        self.check(str(Path(__file__).resolve()) not in frozen["sources"],
                   "standalone recomputation is outside frozen generation sources")
        cases = {case["sample_id"]: case for case in plan["cases"]}
        ids = list(cases)
        self.check(len(ids) == len(plan["cases"]) == 80, "80 planned unique cases")
        self.check(len({case["input"]["doc_id"] for case in cases.values()}) == 80, "80 planned documents")
        results, saved_scores, values = {}, {}, {arm: {} for arm in ARMS}
        costs = {}
        inputs = [plan_path, self.output / "freeze.json", self.output / "metrics.json",
                  self.output / "judgments.jsonl", Path(__file__)]
        for arm in ARMS:
            filename = self.output / "arms" / arm / "results.jsonl"
            generated = rows(filename)
            self.check(len(generated) == 80 and len({r["sample_id"] for r in generated}) == 80,
                       arm + ": 80 unique fresh generated terminals")
            for row in generated:
                key = row["sample_id"], arm
                self.check(row["arm"] == arm and key[0] in cases and key not in results,
                           str(key) + ": terminal identity")
                results[key] = row
            requests_path = filename.with_name("requests.jsonl")
            ledger = rows(requests_path)
            starts = {r["request_id"]: r for r in ledger if r["event"] == "start"}
            ends = {r["request_id"]: r for r in ledger if r["event"] == "end"}
            self.check(len(starts) == sum(r["event"] == "start" for r in ledger), arm + ": unique physical requests")
            self.check(starts.keys() == ends.keys() and len(starts) <= 480, arm + ": settled requests within budget")
            self.check(all(r.get("outcome") == "response_received" for r in ends.values()), arm + ": no unknown transport outcome")
            for row in generated:
                request_ids = [r["request_id"] for r in ledger if r["event"] == "start"
                               and r["sample_id"] == row["sample_id"]]
                self.check(request_ids == row["request_ids"] and len(request_ids) == row["calls"],
                           f"{arm}:{row['sample_id']}: terminal owns every physical request")
                stages = Counter(starts[rid]["stage"] for rid in request_ids)
                self.check(stages.keys() <= {"retrieval", "qa"}
                           and all(count <= 3 for count in stages.values()) and len(request_ids) <= 6,
                           f"{arm}:{row['sample_id']}: original stage retry caps")
            usage = [r["usage"] for r in ends.values() if isinstance(r.get("usage"), dict)]
            costs[arm] = dict(physical_requests=len(starts), completed_requests=len(ends),
                              unknown_request_ids=sorted(set(starts)-set(ends)), usage_known_requests=len(usage),
                              usage_unknown_requests=len(starts)-len(usage),
                              prompt_tokens=sum((r.get("prompt_tokens") or 0) for r in usage),
                              completion_tokens=sum((r.get("completion_tokens") or 0) for r in usage),
                              image_exposures=sum((r.get("image_count", len(r.get("images", []))) or 0)
                                                  * (r.get("n", 1) or 1) for r in starts.values()),
                              http_seconds=sum((r.get("elapsed_seconds", r.get("seconds", 0)) or 0)
                                               for r in ends.values()))
            for field, value in costs[arm].items():
                self.close(value, metrics["costs"]["generation"][arm][field], arm + ": measured " + field)
            inputs += [filename, requests_path]
        for score in rows(self.output / "judgments.jsonl"):
            key = score["sample_id"], score["arm"]
            if not self.check(key in results and key not in saved_scores, str(key) + ": unique known judge row"):
                continue
            saved_scores[key] = score
            row, case = results[key], cases[key[0]]
            expected = digest(dict(sample_id=row["sample_id"], arm=row["arm"], input=case["input"],
                                   predicted_answer=row["predicted_answer"], execution_status=row["execution_status"],
                                   plan_sha256=row["plan_sha256"], trace_sha256=row.get("trace_sha256"),
                                   request_ids=row.get("request_ids")))
            self.check(score["generation_fingerprint"] == expected and score["plan_sha256"] == plan_hash,
                       str(key) + ": independently reconstructed generation fingerprint")
            self.check(row["input"] == case["input"] and row["candidate_pages"] == case["candidate_pages_by_arm"][key[1]],
                       str(key) + ": exact planned input and candidate source")
            self.check(score["predicted_answer"] == row["predicted_answer"]
                       and score["evaluator_sha256"] == EVALUATOR_SHA256
                       and score["judge_model"] == "gpt-6-luna" and score["judge_temperature"] == 0
                       and score["judge_max_tokens"] == 512 and score["add_notanswerable"] is True,
                       str(key) + ": standing final-only judge settings")
            raw, answer = score.get("raw_result"), case["input"]
            if score.get("execution_failure"):
                self.check(row["execution_status"] == "failed" and score["score"] == 0 and raw is None,
                           str(key) + ": transparent terminal-failure zero")
            else:
                self.check(row["execution_status"] == "success" and not score["unresolved_judge"]
                           and not score["judge_truncated"] and isinstance(raw, dict),
                           str(key) + ": successful terminal has a resolved raw judgment")
                if isinstance(raw, dict):
                    self.check(raw.get("score") == score["score"] == score["raw_judge_score"]
                               and raw.get("predicted_answer") == row["predicted_answer"]
                               and raw.get("doc_id") == answer["doc_id"] and raw.get("question") == answer["question"]
                               and raw.get("ground_truth") == answer["answer"]
                               and raw.get("evidence_pages") == answer.get("evidence_pages", []),
                               str(key) + ": exact raw judge identity and score")
            if self.check(score.get("score") in (0, 1), str(key) + ": binary terminal score"):
                values[key[1]][key[0]] = score["score"]
        self.check(len(saved_scores) == 160 and all(len(values[arm]) == 80 for arm in ARMS), "all 160 planned final scores")
        if any(len(values[arm]) != 80 for arm in ARMS):
            raise ValueError("Cannot compute a complete paired contrast while a score is absent or unresolved")
        groups = dict(all=ids, answerable=[s for s in ids if cases[s]["input"]["answer"] != "Not answerable"],
                      NA=[s for s in ids if cases[s]["input"]["answer"] == "Not answerable"])
        for group in sorted({case["group"] for case in cases.values()}):
            groups["cohort_" + group] = [sid for sid in ids if cases[sid]["group"] == group]
        for equal, name in ((True, "same_candidate_set"), (False, "different_candidate_set")):
            groups[name] = [sid for sid in ids if
                            (set(cases[sid]["candidate_pages_by_arm"]["cached"])
                             == set(cases[sid]["candidate_pages_by_arm"]["online"])) is equal]
        for equal, name in ((True, "same_selected_page_set"), (False, "different_selected_page_set")):
            groups[name] = [sid for sid in ids if
                            (set(results[sid, "cached"]["pages_for_qa"])
                             == set(results[sid, "online"]["pages_for_qa"])) is equal]
        self.check(len(groups["same_candidate_set"]) == 55 and len(groups["different_candidate_set"]) == 25,
                   "all 55 unchanged-set and 25 changed-set pairs retained")
        recomputed = {name: contrast(group, cases, values) for name, group in groups.items()}
        for name, statistic in recomputed.items():
            reported = metrics["primary_cached_minus_online"][name]
            self.check(statistic == reported, name + ": exact independent paired statistics, all fields")
            for arm in ARMS:
                expected = metrics["methods"][arm]["groups"][name]
                correct, count = sum(values[arm][sid] for sid in groups[name]), len(groups[name])
                self.check(expected["expected_n"] == expected["resolved_n"] == count and expected["correct"] == correct
                           and expected["accuracy"] == (correct/count if count else None),
                           name + ": independently counted " + arm + " accuracy")
        judge_path = self.output / "judge_requests.jsonl"
        judge_ledger = rows(judge_path)
        starts = {r["request_id"]: r for r in judge_ledger if r["event"] == "request_start"}
        ends = {r["request_id"]: r for r in judge_ledger if r["event"] == "request_end"}
        self.check(starts.keys() == ends.keys() and len(starts) <= 160,
                   "physical judge ledger settled within budget")
        self.check(len(starts) == metrics["costs"]["judge"]["physical_requests"], "independent physical judge count")
        inputs.append(judge_path)
        return dict(passed=not self.errors, errors=self.errors, assertions=self.assertions,
                    model_or_api_calls=0, plan_sha256=plan_hash,
                    recomputed_primary_cached_minus_online=recomputed,
                    recomputed_generation_costs=costs, physical_judge_requests=len(starts),
                    inputs={str(p): sha(p) if p.exists() else None for p in inputs},
                    notes=["No grader statistical helpers were imported.",
                           "All subgroup contrasts are descriptive, including unchanged candidate and selected-page sets.",
                           "Whole documents were independently resampled 20000 times using seed 20261024."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    review = Review(args.output_dir)
    try:
        result = review.run()
    except Exception as error:
        result = dict(passed=False, errors=review.errors + [f"{type(error).__name__}: {error}"],
                      assertions=review.assertions, model_or_api_calls=0)
    output = args.output or args.output_dir / "independent_statistics.json"
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: result[key] for key in ("passed", "assertions", "errors", "model_or_api_calls")}))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
