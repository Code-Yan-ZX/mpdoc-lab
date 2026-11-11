"""Bounded CPU mechanisms for T060 inference experiments.

The eight arms share prompts and preparation calls within each paired comparison.
Differences are page allocation, CPU page selection, or CPU marginalization.
No labels, historical predictions, model services, or judges are read here.
"""
from __future__ import annotations

from collections import defaultdict
from decimal import Decimal, InvalidOperation, localcontext
from itertools import combinations
import json
import hashlib
import math
import random
import re
from typing import Any

from src.t060.common import answer_result, extract_json, normalize_answer

ARMS = {"i1_same", "i1_reorder", "i1_diverse", "i2_relevance", "i2_discriminate", "i4_early", "i4_uniform", "i4_marginal"}
_STOP = set("a an the is are was were be been of in on at for to from and or by as what which how much many does did do according document report please provide".split())


def page_pool(case: dict, limit: int = 5) -> list[int]:
    """Preserve retrieval order; never admit an out-of-document page."""
    n = case.get("n_pages", 0)
    if type(n) is not int or n < 1:
        return []
    pages = []
    for page in case.get("candidate_pages", []):
        if type(page) is int and 1 <= page <= n and page not in pages:
            pages.append(page)
        if len(pages) == limit:
            break
    return pages


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[\w]+(?:[.,][0-9]+)?", str(text).casefold())
            if t not in _STOP and (len(t) > 1 or t.isdigit())}


def _summary(case: dict, page: int) -> str:
    summaries = case.get("summaries", {})
    value = summaries.get(str(page), summaries.get(page, ""))
    return value if isinstance(value, str) else ""


def relevance_scores(case: dict, pages: list[int]) -> dict[int, float]:
    """An auditable IDF-weighted question-term coverage score."""
    question = _tokens(case.get("question", ""))
    terms = {page: _tokens(_summary(case, page)) for page in pages}
    idf = {term: 1.0 + math.log((len(pages) + 1) /
                              (1 + sum(term in ts for ts in terms.values())))
           for term in question}
    return {page: sum(idf[t] for t in question & terms[page]) for page in pages}


def diverse_pairs(case: dict, pages: list[int]) -> list[list[int]]:
    """Keep one baseline pair and maximize coverage with two alternative pairs.

    The objective is lexicographic: best worst-pair question coverage, distinct
    page coverage, then total query relevance. This does not certify sufficiency
    or statistical independence. Every pair contains full original pages.
    """
    base = pages[:2]
    if len(pages) <= 2:
        return [base[:] for _ in range(3)]
    possible = [list(pair) for pair in combinations(pages, 2) if list(pair) != base]
    q = _tokens(case.get("question", ""))
    terms = {p: _tokens(_summary(case, p)) for p in pages}
    rel = relevance_scores(case, pages)

    def objective(extra: tuple[list[int], list[int]]) -> tuple:
        bundles = [base, *extra]
        coverage = [len(q & set().union(*(terms[p] for p in pair))) for pair in bundles]
        return (min(coverage), len(set().union(*(set(pair) for pair in bundles))),
                sum(coverage), sum(rel[p] for pair in bundles for p in pair))

    # itertools order gives a reproducible retrieval-rank tie break.
    best = max(combinations(possible, 2), key=objective)
    return [base, list(best[0]), list(best[1])]


def _parsed(response: dict) -> dict:
    if response.get("finish_reason") not in (None, "stop", "eos"):
        raise ValueError("incomplete_model_response")
    value = response.get("parsed")
    if not isinstance(value, dict):
        value = extract_json(response.get("text", ""))
    if not isinstance(value, dict):
        raise ValueError("expected_json_object")
    return value


def _event(stage: str, response: dict, pages: list[int], **extra: Any) -> dict:
    return {"stage": stage, "request_id": response.get("request_id"),
            "pages": pages, **extra}


def _failed(reason: str, trace: list, mechanism: dict) -> dict:
    return {"answer": "", "valid": False, "trace": trace,
            "mechanism": {**mechanism, "failure": reason}}


def provenance_groups(candidates: list[dict]) -> list[dict]:
    """Expose repeated readings of the same source atom to the adjudicator.

    The key excludes the claimed value: conflicting readings of the same cell
    are still dependent. A page-level claim is intentionally coarse. Different
    pages do not establish independent truth; this is a dependency indicator.
    """
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, candidate in enumerate(candidates):
        for item in candidate.get("evidence", []):
            if not isinstance(item, dict):
                continue
            page = item.get("page")
            if type(page) is not int or page not in candidate.get("pages", []):
                continue
            locator = str(item.get("locator", "")).strip().casefold()
            key = (page, locator or "unspecified_region")
            if i not in groups[key]:
                groups[key].append(i)
    return [{"page": page, "locator": locator, "candidate_indices": indices}
            for (page, locator), indices in sorted(groups.items())]


def _i1(case: dict, api: Any, arm: str) -> dict:
    pages = page_pool(case)
    mechanism = {"arm": arm, "budget_calls": 4,
                 "candidate_count": 3, "pool": pages,
                 "allocation": {"i1_same": "same_pair", "i1_reorder": "same_pair_reordered",
                                "i1_diverse": "query_coverage_and_source_diversity"}[arm]}
    if not pages:
        return _failed("no_valid_candidate_pages", [], mechanism)
    pairs = ([pages[:2] for _ in range(3)] if arm != "i1_diverse"
             else diverse_pairs(case, pages))
    if arm == "i1_reorder" and len(pages) >= 2:
        seed = int(hashlib.sha256(str(case.get("sample_id", "")).encode()).hexdigest()[:16], 16)
        rng = random.Random(seed)
        for pair in pairs:
            rng.shuffle(pair)
        # Three Bernoulli swaps can all be identity. Guarantee that this control
        # actually perturbs the order while preserving all evidence and budget.
        if all(pair == pages[:2] for pair in pairs):
            pairs[1].reverse()
    mechanism.update(page_pairs=pairs, logical_page_exposures=sum(map(len, pairs)),
                     distinct_exposed_pages=len(set().union(*(set(p) for p in pairs))),
                     independence_claim=False, completeness_guarantee=False)
    prompt = (
        "Answer the question from the supplied original pages. Do not invent missing "
        "evidence. If the pages cannot support an answer, use 'Not answerable'. "
        "Return JSON only: {\"answer\":\"string\",\"evidence\":[{\"page\":1,"
        "\"locator\":\"table name / row / column or region\",\"value\":\"observed text\"}],"
        "\"missing\":\"brief missing dependency, or empty\"}. "
        "Use physical page numbers provided with the images, not printed page labels.\n"
        "Question: " + str(case.get("question", "")))
    candidates, trace = [], []
    for i, pair in enumerate(pairs):
        stage = f"i1_sample_{i}"
        response = api.ask(case, stage, prompt, pages=pair, max_tokens=1024, temperature=0.7)
        trace.append(_event(stage, response, pair))
        try:
            candidate = _parsed(response)
            if not isinstance(candidate.get("answer"), str) or not candidate["answer"].strip():
                raise ValueError("invalid_candidate_answer")
            evidence = candidate.get("evidence", [])
            if not isinstance(evidence, list):
                raise ValueError("invalid_candidate_evidence")
            candidates.append({"answer": candidate["answer"], "evidence": evidence,
                               "missing": str(candidate.get("missing", "")), "pages": pair})
        except (ValueError, TypeError, KeyError) as exc:
            return _failed(str(exc), trace, mechanism)
    groups = provenance_groups(candidates)
    mechanism["provenance_groups"] = groups
    mechanism["repeated_source_groups"] = sum(len(g["candidate_indices"]) > 1 for g in groups)
    final_prompt = (
        "Resolve the candidates using their cited observations and missing dependencies. "
        "Repeated observations from the same source are dependent and are not extra votes. "
        "Different sources also do not guarantee correctness. You have candidate records, "
        "not the original images. Preserve uncertainty when support is insufficient. "
        "Return JSON only: {\"answer\":\"string\"}.\nQuestion: "
        + str(case.get("question", "")) + "\nCandidate records:\n"
        + json.dumps(candidates, ensure_ascii=False) + "\nShared source groups:\n"
        + json.dumps(groups, ensure_ascii=False))
    response = api.ask(case, "i1_adjudicate", final_prompt, pages=[], max_tokens=1024, temperature=0)
    trace.append(_event("i1_adjudicate", response, []))
    return answer_result(response, trace=trace, mechanism=mechanism)


def _term_match(term: str, text: str) -> float:
    needles, haystack = _tokens(term), _tokens(text)
    return len(needles & haystack) / len(needles) if needles else 0.0


def choose_evidence_page(case: dict, candidates: list[dict], *, discriminate: bool) -> tuple[int, dict]:
    """Choose an actual page using summaries, not a prompt-only planner change.

    Candidate discrimination is a heuristic disagreement-coverage acquisition
    function, not calibrated Bayesian value of information.
    """
    pages = page_pool(case)
    if not pages:
        raise ValueError("no_valid_candidate_pages")
    relevance = relevance_scores(case, pages)
    distinct = {}
    for candidate in candidates:
        key = normalize_answer(candidate.get("answer", ""))
        if key and key not in distinct:
            distinct[key] = candidate
    hypotheses = list(distinct.values())
    scores, support = {}, {}
    for page in pages:
        values = []
        for candidate in hypotheses:
            terms = candidate.get("evidence_terms", [])
            terms = [t for t in terms if isinstance(t, str) and t.strip()]
            if not terms:
                terms = [candidate["answer"]]
            values.append(sum(_term_match(t, _summary(case, page)) for t in terms) / len(terms))
        support[page] = values
        # Absolute pairwise contrast: evidence common to all hypotheses cannot
        # discriminate them. This deliberately differs from question relevance.
        contrasts = [abs(a - b) for a, b in combinations(values, 2)]
        scores[page] = sum(contrasts) / len(contrasts) if contrasts else 0.0
    informative = len(hypotheses) > 1 and max(scores.values()) > 0
    use_discrimination = discriminate and informative
    selected = max(pages, key=lambda p: (scores[p], relevance[p]) if use_discrimination else (relevance[p],))
    return selected, {"selection": "candidate_contrast" if use_discrimination else "question_relevance",
                      "discrimination_unavailable": bool(discriminate and not informative),
                      "candidate_count_distinct": len(hypotheses),
                      "relevance_scores": relevance, "contrast_scores": scores,
                      "candidate_support_scores": support, "selected_page": selected,
                      "is_calibrated_voi": False}


def _i2(case: dict, api: Any, arm: str) -> dict:
    pages = page_pool(case)
    mechanism = {"arm": arm, "budget_calls": 2, "pool": pages,
                 "shared_preparation_stage": "i2_prepare"}
    if not pages:
        return _failed("no_valid_candidate_pages", [], mechanism)
    prompt = (
        "Inspect the supplied pages and propose 2 or 3 plausible distinct answers. "
        "Do not invent observations or force alternatives when the evidence is decisive. "
        "For each candidate list up to 5 short discriminating evidence terms: the value, "
        "entity, date, unit, or row/column labels that would support that interpretation. "
        "These are hypotheses to verify, not established facts. Return JSON only: "
        "{\"candidates\":[{\"answer\":\"string\",\"evidence_terms\":[\"term\"]}]}.\nQuestion: "
        + str(case.get("question", "")))
    response = api.ask(case, "i2_prepare", prompt, pages=pages[:2], max_tokens=1024, temperature=0)
    trace = [_event("i2_prepare", response, pages[:2])]
    try:
        candidates = _parsed(response).get("candidates")
        if not isinstance(candidates, list) or not 1 <= len(candidates) <= 3:
            raise ValueError("invalid_candidate_count")
        for item in candidates:
            if (not isinstance(item, dict) or not isinstance(item.get("answer"), str)
                    or not item["answer"].strip() or not isinstance(item.get("evidence_terms", []), list)):
                raise ValueError("invalid_candidate_record")
        selected, diagnostic = choose_evidence_page(case, candidates, discriminate=arm == "i2_discriminate")
    except (ValueError, TypeError, KeyError) as exc:
        return _failed(str(exc), trace, mechanism)
    mechanism.update(diagnostic)
    final_prompt = (
        "Use the supplied original page to verify the candidate interpretations. "
        "Candidates are hypotheses, not facts. Return the best supported answer; "
        "use 'Not answerable' if evidence is insufficient. Return JSON only: "
        "{\"answer\":\"string\"}.\nQuestion: " + str(case.get("question", ""))
        + "\nCandidates: " + json.dumps(candidates, ensure_ascii=False))
    response = api.ask(case, "i2_answer", final_prompt, pages=[selected], max_tokens=1024, temperature=0)
    trace.append(_event("i2_answer", response, [selected]))
    return answer_result(response, trace=trace, mechanism=mechanism)


_SCALES = {"": Decimal(1), "1": Decimal(1), "one": Decimal(1),
           "thousand": Decimal(1000), "k": Decimal(1000),
           "million": Decimal(1000000), "m": Decimal(1000000),
           "billion": Decimal(1000000000), "bn": Decimal(1000000000)}
_UNITS = {"": ("number", Decimal(1)), "number": ("number", Decimal(1)),
          "dimensionless": ("number", Decimal(1)), "fraction": ("number", Decimal(1)),
          "ratio": ("number", Decimal(1)), "%": ("number", Decimal("0.01")),
          "percent": ("number", Decimal("0.01")), "percentage": ("number", Decimal("0.01")),
          "bps": ("number", Decimal("0.0001")), "basis points": ("number", Decimal("0.0001")),
          "$": ("USD", Decimal(1)), "usd": ("USD", Decimal(1)), "dollars": ("USD", Decimal(1)),
          "eur": ("EUR", Decimal(1)), "€": ("EUR", Decimal(1)),
          "cny": ("CNY", Decimal(1)), "rmb": ("CNY", Decimal(1)),
          "gbp": ("GBP", Decimal(1)), "£": ("GBP", Decimal(1)),
          "count": ("count", Decimal(1)), "people": ("people", Decimal(1)),
          "years": ("years", Decimal(1)), "year": ("years", Decimal(1))}


def canonical_number(value: Any, unit: str, scale: str = "") -> tuple[str, str]:
    """Canonicalize an explicit number and unit with Decimal, never eval()."""
    if isinstance(value, bool) or not isinstance(value, (str, int, float)):
        raise ValueError("invalid_numeric_value")
    text = str(value).strip().replace("−", "-")
    if text.startswith("(") and text.endswith(")"):
        text = "-" + text[1:-1]
    if "," in text:
        if not re.fullmatch(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?", text):
            raise ValueError("ambiguous_numeric_separator")
        text = text.replace(",", "")
    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d{1,3})?", text):
        raise ValueError("invalid_numeric_literal")
    if len(text) > 100:
        raise ValueError("numeric_literal_too_long")
    unit, scale = str(unit).strip().casefold(), str(scale).strip().casefold()
    if unit not in _UNITS or scale not in _SCALES:
        raise ValueError("unsupported_unit_or_scale")
    try:
        with localcontext() as context:
            context.prec = 150
            number = Decimal(text)
            dimension, factor = _UNITS[unit]
            number *= factor * _SCALES[scale]
            if not number.is_finite() or abs(number.adjusted()) > 100:
                raise ValueError("nonfinite_or_excessive_number")
            canonical = format(number.normalize(), "f") if number else "0"
    except InvalidOperation as exc:
        raise ValueError("invalid_numeric_value") from exc
    return dimension, canonical


def _numeric_answer_consistent(answer: str, numeric: dict, canonical: tuple[str, str]) -> bool:
    """Check the displayed answer against its numerical grouping metadata.

    A bare value may inherit the explicit unit/scale field, since benchmark
    questions commonly request the unit without repeating it in the answer.
    Explicit answer units always take precedence and may never be overwritten.
    Complex prose quantities fail rather than being silently misgrouped.
    """
    text = answer.strip().replace("−", "-").casefold()
    match = re.fullmatch(
        r"(?P<prefix>[$€£])?\s*(?P<value>[+-]?(?:\d[\d,]*(?:\.\d*)?|\.\d+)(?:e[+-]?\d{1,3})?|\([\d,.]+\))"
        r"\s*(?P<tail>.*)", text)
    if not match:
        return False
    value, tail = match["value"], match["tail"].strip()
    explicit_scale = ""
    for scale in sorted((s for s in _SCALES if s and s != "1"), key=len, reverse=True):
        if tail == scale or tail.startswith(scale + " "):
            explicit_scale, tail = scale, tail[len(scale):].strip()
            break
    if match["prefix"] and tail:
        # A prefix plus a conflicting suffix must not inherit metadata.
        if tail not in _UNITS or _UNITS[tail][0] != _UNITS[match["prefix"]][0]:
            return False
    unit = match["prefix"] or tail or str(numeric.get("unit", ""))
    scales = [explicit_scale] if explicit_scale else ["", str(numeric.get("scale", ""))]
    for scale in scales:
        try:
            if canonical_number(value, unit, scale) == canonical:
                return True
        except ValueError:
            continue
    return False


def aggregate_parses(parses: list[dict], *, marginal: bool, allowed_pages: list[int], uniform: bool = False) -> dict:
    """MAP over interpretations versus marginal probability over answer values.

    Log weights are model-reported plausibilities, not calibrated posteriors.
    Exact duplicate interpretations receive no repeated probability mass.
    """
    if not isinstance(parses, list) or len(parses) != 3:
        raise ValueError("expected_exactly_three_local_parses")
    validated, rejected, seen = [], [], set()
    for index, item in enumerate(parses):
        try:
            if not isinstance(item, dict):
                raise ValueError("invalid_parse_record")
            answer = item.get("answer")
            interpretation = item.get("interpretation")
            page = item.get("page")
            if (not isinstance(answer, str) or not answer.strip()
                    or not isinstance(interpretation, str) or not interpretation.strip()):
                raise ValueError("missing_answer_or_interpretation")
            if type(page) is not int or page not in allowed_pages:
                raise ValueError("parse_page_not_observed")
            weight = item.get("log_weight")
            if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight):
                raise ValueError("invalid_log_weight")
            numeric = item.get("numeric")
            if isinstance(numeric, dict):
                canonical = canonical_number(numeric.get("value"), numeric.get("unit", ""), numeric.get("scale", ""))
                if not _numeric_answer_consistent(answer, numeric, canonical):
                    raise ValueError("answer_numeric_metadata_disagree")
                key = ("numeric", *canonical)
            elif numeric is None:
                normalized = item.get("normalized_answer")
                if not isinstance(normalized, str) or not normalized.strip():
                    raise ValueError("missing_normalized_text_answer")
                # Text normalization may only remove surface variation; reject
                # arbitrary model-provided answer rewriting as grouping evidence.
                if normalize_answer(normalized) != normalize_answer(answer):
                    raise ValueError("normalized_text_changes_answer")
                key = ("text", normalize_answer(answer))
            else:
                raise ValueError("invalid_numeric_record")
            fingerprint = (page, normalize_answer(interpretation), key)
            if fingerprint in seen:
                rejected.append({"index": index, "reason": "duplicate_interpretation"})
                continue
            seen.add(fingerprint)
            validated.append({"index": index, "answer": answer.strip(), "key": key,
                              "log_weight": float(weight), "page": page,
                              "interpretation": interpretation.strip()})
        except (ValueError, TypeError, InvalidOperation) as exc:
            rejected.append({"index": index, "reason": str(exc)})
    # Fail closed on malformed alternatives: dropping a nonduplicate candidate
    # silently changes the distribution being compared by the two arms.
    if any(r["reason"] != "duplicate_interpretation" for r in rejected):
        raise ValueError("invalid_local_parses: " + json.dumps(rejected, ensure_ascii=False))
    if len(validated) < 2:
        raise ValueError("insufficient_distinct_interpretations")
    offset = max(p["log_weight"] for p in validated)
    total = sum(math.exp(p["log_weight"] - offset) for p in validated)
    for parse in validated:
        parse["probability"] = (1.0 / len(validated) if uniform
                                else math.exp(parse["log_weight"] - offset) / total)
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for parse in validated:
        groups[parse["key"]].append(parse)
    mass = {key: sum(p["probability"] for p in group) for key, group in groups.items()}
    map_parse = max(validated, key=lambda p: p["log_weight"])
    if marginal:
        key = max(groups, key=lambda k: (mass[k], max(p["log_weight"] for p in groups[k])))
        selected = max(groups[key], key=lambda p: p["log_weight"])
    else:
        selected = map_parse
    return {"answer": selected["answer"], "selected_parse_index": selected["index"],
            "selected_answer_key": list(selected["key"]), "map_parse_index": map_parse["index"],
            "aggregation": ("uniform_answer_marginal" if uniform else "answer_marginal") if marginal else "interpretation_map",
            "validated_parses": validated, "rejected_parses": rejected,
            "answer_masses": [{"key": list(k), "probability": v} for k, v in mass.items()],
            "weight_semantics": ("uniform_over_unique_interpretations" if uniform
                                 else "model_reported_uncalibrated_relative_plausibility")}


def _i4(case: dict, api: Any, arm: str) -> dict:
    pages = page_pool(case)[:2]
    mechanism = {"arm": arm, "budget_calls": 1, "pages": pages,
                 "shared_preparation_stage": "i4_parse", "aggregation_on_cpu": True}
    if not pages:
        return _failed("no_valid_candidate_pages", [], mechanism)
    prompt = (
        "Read the original pages and retain exactly 3 plausible local interpretations "
        "of uncertain OCR, table row/column binding, unit/scale, or arithmetic. "
        "For each interpretation compute its implied answer. Distinct interpretations "
        "may imply the same answer. Do not duplicate an identical interpretation to "
        "increase its weight. Assign a finite numeric log_weight indicating relative "
        "plausibility (higher is more plausible); these need not sum to one. "
        "If three defensible interpretations do not exist, return {\"parses\":[]} "
        "instead of inventing facts. Use physical page numbers supplied with images. "
        "Return JSON only: {\"parses\":[{\"page\":1,\"interpretation\":\"source binding and computation\","
        "\"answer\":\"final answer string\",\"normalized_answer\":\"same answer with surface whitespace removed\","
        "\"log_weight\":-0.5,\"numeric\":{\"value\":\"15\",\"unit\":\"percent\",\"scale\":\"\"}}]}. "
        "For numeric answers, value/unit/scale describe the ANSWER, not a source operand. "
        "Write numeric answer strings as bare quantities such as '15%', '0.15', or '15 million USD', without prose. "
        "Allowed units: number, fraction, ratio, percent, %, bps, USD, EUR, CNY, GBP, "
        "count, people, years. Allowed scales: empty, thousand, million, billion. "
        "For genuinely nonnumeric answers set numeric to null and keep normalized_answer "
        "identical to answer except case/whitespace.\nQuestion: " + str(case.get("question", "")))
    response = api.ask(case, "i4_parse", prompt, pages=pages, max_tokens=2048, temperature=0)
    trace = [_event("i4_parse", response, pages)]
    try:
        result = aggregate_parses(_parsed(response).get("parses"), marginal=arm != "i4_early",
                                  uniform=arm == "i4_uniform", allowed_pages=pages)
    except (ValueError, TypeError, KeyError) as exc:
        return _failed(str(exc), trace, mechanism)
    answer = result.pop("answer")
    mechanism.update(result)
    return {"answer": answer, "valid": True, "trace": trace, "mechanism": mechanism}


def run(case: dict, api: Any, arm: str, workdir: Any) -> dict:
    """Public runner interface. workdir is intentionally unused: API journals calls."""
    if arm not in ARMS:
        raise ValueError(f"Unsupported inference arm: {arm}")
    if arm.startswith("i1_"):
        return _i1(case, api, arm)
    if arm.startswith("i2_"):
        return _i2(case, api, arm)
    return _i4(case, api, arm)
