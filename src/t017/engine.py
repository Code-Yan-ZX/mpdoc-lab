"""CPU-only T017 execution engine with deterministic summary navigation.

``call(content, stage, max_tokens, pages, image_hashes) -> (raw, record)``
must retain model usage/finish_reason and use the experiment's shared decoder.
``image_content(pages, prompt) -> (content, ordered_pages, image_hashes)``
must attach labels and original images in exactly that order. Hash rows have
``page`` and ``sha256`` keys. This module checks mappings, not image truth or
whether model quotes really appear in an image. No model, GPU or API imports.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
import ast
import hashlib
import json
import math
import re
from typing import Any

from .prompts import final_prompt, grounding_prompt, selection_prompt

TOKEN_BUDGETS = {"grounding": 2400, "selection": 1000, "final": 2000}
FACT_FIELDS = ("id", "statement", "quote", "entity", "year", "metric", "value", "unit", "basis")
FINAL_STATUSES = {"found", "insufficient", "budget_exhausted", "document_not_provided"}


def _page(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str) and re.fullmatch(r"\s*\d+\s*", value):
        return int(value) if int(value) > 0 else None
    return None


def _pages(values: Sequence[Any], count: int) -> list[int]:
    result = []
    for value in values:
        page = _page(value)
        if page is not None and page <= count and page not in result:
            result.append(page)
    return result


def _clean(raw: str) -> str:
    cleaned = re.sub(r"<think\b[^>]*>.*?</think\s*>", "", raw or "", flags=re.S | re.I)
    return re.sub(r"<think\b[^>]*>.*$", "", cleaned, flags=re.S | re.I).strip()


def parse_object(raw: str, marker: str = "facts") -> tuple[dict[str, Any] | None, list[str]]:
    """Read complete JSON objects in prose/fences without repairing JSON syntax."""
    cleaned, pos, objects = _clean(raw), 0, []
    decoder = json.JSONDecoder()
    while True:
        start = cleaned.find("{", pos)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(cleaned, start)
        except (ValueError, TypeError):
            pos = start + 1
            continue
        if isinstance(obj, dict) and marker in obj:
            objects.append(obj)
        pos = end
    return (objects[-1], []) if objects else (None, ["missing_or_invalid_json"])


def _facts(value: Any, allowed_pages: Sequence[int]) -> tuple[list[dict], list[dict]]:
    accepted, rejected, seen = [], [], set()
    if not isinstance(value, list):
        return [], [{"index": None, "reason": "facts_is_not_a_list"}]
    for index, row in enumerate(value):
        reason = None
        if not isinstance(row, Mapping):
            reason = "fact_is_not_an_object"
        else:
            page = _page(row.get("page"))
            if page not in allowed_pages:
                reason = "citation_not_in_read_pages"
            elif not isinstance(row.get("quote"), str) or not row["quote"].strip():
                reason = "missing_visible_quote"
            elif not isinstance(row.get("statement"), str) or not row["statement"].strip():
                reason = "missing_statement"
        if reason:
            rejected.append({"index": index, "reason": reason, "reported_fact": row})
            continue
        fact = {key: row.get(key, "") for key in FACT_FIELDS}
        fact["page"] = page
        key = (page, fact["statement"], fact["quote"])
        if key in seen:
            rejected.append({"index": index, "reason": "duplicate_fact", "reported_fact": row})
            continue
        accepted.append(fact)
        seen.add(key)
    return accepted, rejected


def parse_state(raw: str, pages: Sequence[int], previous: Mapping | None = None) -> dict[str, Any]:
    obj, notes = parse_object(raw)
    required = {"facts": list, "constraints": list, "missing": list, "conflicts": list,
                "next_query": str, "sufficient": bool}
    valid = obj is not None and all(isinstance(obj.get(key), kind) for key, kind in required.items())
    if obj is not None and not valid:
        notes.append("invalid_state_schema")
    if valid:
        facts, rejected = _facts(obj["facts"], pages)
        state = {key: obj[key] for key in required}
        state["facts"] = facts
    else:
        # Preserve only previously accepted reported facts; no partial new state
        # from malformed output is silently promoted to valid evidence.
        facts, _ = _facts((previous or {}).get("facts", []), pages)
        state = {"facts": facts, "constraints": [], "missing": ["State output was invalid; inspect additional pages."],
                 "conflicts": [], "next_query": "", "sufficient": False}
        rejected = []
    state.update(parse_valid=valid, parser_notes=notes, rejected_facts=rejected,
                 provenance_check="read-page membership and nonempty quote only; not independent verification")
    return state


def _tokens(value: str) -> list[str]:
    # English benchmark terms, numbers, and individual CJK characters.
    return re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", value.lower())


def bm25_rank(query: str, summaries: Mapping[int, str]) -> list[dict[str, Any]]:
    """Standard positive-IDF BM25, k1=1.5/b=.75, stable page-ID ties."""
    pages = sorted(summaries)
    terms = {page: Counter(_tokens(summaries[page])) for page in pages}
    lengths = {page: sum(terms[page].values()) for page in pages}
    average = sum(lengths.values()) / len(pages) if pages else 1.0
    average = average or 1.0
    query_terms = sorted(set(_tokens(query)))
    df = {term: sum(term in terms[page] for page in pages) for term in query_terms}
    scores = []
    for page in pages:
        score = 0.0
        for term in query_terms:
            freq = terms[page][term]
            if freq:
                idf = math.log(1 + (len(pages) - df[term] + .5) / (df[term] + .5))
                score += idf * freq * 2.5 / (freq + 1.5 * (1 - .75 + .75 * lengths[page] / average))
        scores.append({"page": page, "bm25_score": round(score, 12)})
    return sorted(scores, key=lambda row: (-row["bm25_score"], row["page"]))


def candidate_pool(query: str, summaries: Mapping[int, str], count: int,
                   legacy: Sequence[int], read: Sequence[int]) -> dict[str, Any]:
    ranked = bm25_rank(query, summaries)
    bm_top = ranked[:20]
    legacy = [page for page in _pages(legacy, count)[:30] if page in summaries]
    neighbors = sorted({p + delta for p in read for delta in (-1, 1)
                        if 1 <= p + delta <= count and p + delta in summaries})
    sources: dict[int, list[str]] = {}
    for name, values in (("legacy_top30", legacy), ("bm25_top20", [row["page"] for row in bm_top]),
                         ("read_page_neighbor", neighbors)):
        for page in values:
            sources.setdefault(page, []).append(name)
    scores = {row["page"]: row["bm25_score"] for row in ranked}
    legacy_order = {page: i for i, page in enumerate(legacy)}
    rows = [{"page": page, "summary": summaries.get(page, ""), "bm25_score": scores.get(page, 0.0),
             "sources": source, "already_read": page in read}
            for page, source in sources.items()]
    rows.sort(key=lambda row: (-row["bm25_score"], legacy_order.get(row["page"], 10**9), row["page"]))
    for rank, row in enumerate(rows, 1):
        row["candidate_rank"] = rank
    unread = [row for row in rows if not row["already_read"]]
    return {"query": query, "bm25_top20": bm_top, "legacy_top30": legacy, "neighbor_pages": neighbors,
            "ranked_union": rows, "displayed": unread[:50], "unread_union_count": len(unread)}


def parse_selection(raw: str, candidates: Sequence[Mapping[str, Any]], limit: int) -> dict[str, Any]:
    allowed = [row["page"] for row in candidates]
    matches = list(re.finditer(r"<selected_pages>(.*?)</selected_pages>", _clean(raw), flags=re.S | re.I))
    block = matches[-1].group(1).strip() if matches else ""
    valid = bool(re.fullmatch(r"\d+(?:\s*,\s*\d+)*", block))
    reported = [int(value.strip()) for value in block.split(",")] if valid else []
    notes = []
    if not valid:
        notes.append("missing_or_malformed_final_selected_pages_tag")
    if len(reported) != len(set(reported)):
        valid = False
        notes.append("duplicate_selected_page")
    if any(page not in allowed for page in reported):
        valid = False
        notes.append("selected_page_not_in_displayed_unread_candidates")
    if len(reported) > limit:
        valid = False
        notes.append("selection_exceeds_per_round_limit")
    selected = reported if valid else allowed[:limit]
    return {"selected_pages": selected, "reported_pages": reported, "parse_valid": valid,
            "fallback": not valid, "parser_notes": notes}


def check_calculation(value: Any) -> dict[str, Any]:
    """Check a reported arithmetic claim and its precision; never replace an answer."""
    from decimal import Decimal, DecimalException, ROUND_HALF_UP

    if value is None:
        return {"provided": False, "checked": False, "valid": None,
                "reason": "no_numeric_consistency_check_requested", "validation_mode": None,
                "rounding_quantum": None, "rounded_evaluated_result": None}
    result = {"provided": True, "checked": False, "valid": False,
              "reported": value, "validation_mode": None, "rounding_quantum": None,
              "rounded_evaluated_result": None,
              "scope": "arithmetic consistency including reported decimal precision only; does not verify question-required precision, operand provenance, statistical basis or units"}
    if not isinstance(value, Mapping):
        return dict(result, reason="calculation_not_an_object")
    expression, claimed = value.get("expression"), value.get("result")
    if (not isinstance(expression, str) or not expression.strip() or len(expression) > 512
            or isinstance(claimed, bool) or not isinstance(claimed, (int, float))):
        return dict(result, reason="invalid_expression_or_result_schema")
    try:
        if not math.isfinite(claimed):
            return dict(result, reason="nonfinite_result")
        tree = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(tree)) > 100:
            return dict(result, reason="expression_too_complex")

        def evaluate(node: ast.AST) -> float:
            if isinstance(node, ast.Expression):
                answer = evaluate(node.body)
            elif isinstance(node, ast.Constant) and not isinstance(node.value, bool) and isinstance(node.value, (int, float)):
                answer = float(node.value)
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                operand = evaluate(node.operand)
                answer = operand if isinstance(node.op, ast.UAdd) else -operand
            elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
                left, right = evaluate(node.left), evaluate(node.right)
                if isinstance(node.op, ast.Add):
                    answer = left + right
                elif isinstance(node.op, ast.Sub):
                    answer = left - right
                elif isinstance(node.op, ast.Mult):
                    answer = left * right
                else:
                    answer = left / right
            else:
                raise ValueError("forbidden_expression_node")
            if not math.isfinite(answer):
                raise ValueError("nonfinite_arithmetic")
            return answer

        evaluated = evaluate(tree)
    except (SyntaxError, TypeError, ValueError, ZeroDivisionError, OverflowError, RecursionError) as exc:
        return dict(result, reason=f"invalid_arithmetic:{type(exc).__name__}:{exc}")
    matches = math.isclose(evaluated, claimed, rel_tol=1e-6, abs_tol=1e-8)
    checked = dict(result, checked=True, valid=matches, evaluated_result=evaluated,
                   validation_mode="exact", reason="consistent" if matches else "reported_result_does_not_match_expression",
                   relative_tolerance=1e-6, absolute_tolerance=1e-8)
    if not matches:
        reported_decimal = Decimal(str(claimed))
        exponent = reported_decimal.as_tuple().exponent
        if -12 <= exponent <= 0:
            quantum = Decimal(1).scaleb(exponent)
            try:
                rounded = Decimal(str(evaluated)).quantize(quantum, rounding=ROUND_HALF_UP)
            except DecimalException as exc:
                checked["rounding_check_error"] = type(exc).__name__
            else:
                matches = rounded == reported_decimal
                checked.update(valid=matches, validation_mode="reported_precision_rounding",
                               rounding_quantum=str(quantum), rounded_evaluated_result=str(rounded),
                               reason="consistent_at_reported_precision" if matches else "reported_result_does_not_match_expression")
    return checked


def parse_final(raw: str, pages: Sequence[int], new_pages: Sequence[int], baseline: Any) -> dict[str, Any]:
    obj, notes = parse_object(raw)
    required = {"facts": list, "answer": str, "revise": bool, "supporting_pages": list,
                "reason": str, "missing": list, "conflicts": list, "status": str}
    valid = (obj is not None and all(isinstance(obj.get(key), kind) for key, kind in required.items())
             and obj.get("status") in FINAL_STATUSES
             and (obj["revise"] is False or bool(obj["answer"].strip())))
    if obj is not None and not valid:
        notes.append("invalid_final_schema")
    facts, rejected = _facts(obj.get("facts", []) if obj else [], pages)
    # Support declarations must themselves be exact and point to attached pages.
    raw_support = obj.get("supporting_pages", []) if obj else []
    support = _pages(raw_support if isinstance(raw_support, list) else [], max(pages, default=0))
    support_valid = (isinstance(raw_support, list) and len(support) == len(raw_support)
                     and all(page in pages for page in support))
    if not support_valid:
        notes.append("invalid_supporting_pages")
    new_support = sorted({fact["page"] for fact in facts} & set(new_pages) & set(support))
    proposed = obj.get("answer", "") if obj and isinstance(obj.get("answer"), str) else ""
    if re.fullmatch(r"\s*not answerable[.!]?\s*", proposed, re.I):
        proposed = "Not answerable"
    else:
        proposed = proposed.strip()
    calculation = check_calculation(obj.get("calculation") if obj else None)
    calculation_valid = not calculation["provided"] or calculation["valid"] is True
    revised = bool(valid and support_valid and calculation_valid and obj["revise"] is True and new_support and proposed != baseline)
    if obj and obj.get("revise") is True and not new_support:
        notes.append("revision_rejected_without_new_page_fact_and_support_citation")
    if not calculation_valid:
        notes.append("revision_rejected_invalid_or_inconsistent_arithmetic")
    return {"answer": proposed if revised else baseline, "proposed_answer": proposed,
            "revised": revised, "requested_revise": obj.get("revise") if obj else None,
            "parse_valid": valid, "parser_notes": notes, "facts": facts, "rejected_facts": rejected,
            "supporting_pages": support, "new_page_support": new_support,
            "reason": obj.get("reason", "") if obj else "", "missing": obj.get("missing", []) if obj else [],
            "conflicts": obj.get("conflicts", []) if obj else [],
            "status": obj.get("status", "insufficient") if obj else "insufficient",
            "calculation_check": calculation,
            "reported": obj, "provenance_check": "structural source gate; model facts/quotes are not independently verified"}


def run(sample_id: str, question: str, doc_id: str, baseline_answer: str | list,
        initial_pages: Sequence[int], summaries: Mapping[int, str], page_count: int,
        call: Callable, image_content: Callable, *, policy: str = "constraint",
        candidate_pages: Sequence[int] = (), rounds: int = 2, new_pages: int = 2) -> dict[str, Any]:
    """Run fixed complete grounding/selection cycles, then one common vision final.

    Sufficient is logged as would_stop and never shortens this fixed-budget run.
    Actual candidate exhaustion stops cycles rather than making empty calls.
    Model/transport exceptions propagate for the runner to preserve failed calls.
    """
    if policy not in {"constraint", "operator", "generic"}:
        raise ValueError("policy must be constraint/operator or generic")
    if not isinstance(page_count, int) or isinstance(page_count, bool) or page_count < 0:
        raise ValueError("page_count must be a nonnegative integer")
    if isinstance(rounds, bool) or not isinstance(rounds, int) or rounds < 1:
        raise ValueError("rounds must be positive")
    if isinstance(new_pages, bool) or not isinstance(new_pages, int) or new_pages < 1:
        raise ValueError("new_pages must be positive")
    if not isinstance(baseline_answer, (str, list)):
        raise TypeError("baseline_answer must be a string or historical list for exact preservation")
    initial = _pages(initial_pages, page_count)
    if len(initial) != len(initial_pages):
        raise ValueError("initial_pages must be distinct valid PDF page IDs")
    normalized = {}
    for key, value in summaries.items():
        page = _page(key)
        if page is not None and page <= page_count:
            if isinstance(value, Mapping):
                value = value.get("summary", "")
            normalized[page] = str(value or "")
    trace: dict[str, Any] = {"sample_id": sample_id, "question": question, "doc_id": doc_id,
        "policy": policy, "baseline_answer": baseline_answer, "initial_pages": sorted(initial),
        "rounds": [], "calls": [], "budget": {"rounds": rounds, "new_pages_per_round": new_pages,
        "token_caps": dict(TOKEN_BUDGETS), "maximum_additional_pages": rounds * new_pages},
        "summary_navigation": "legacy top30 union BM25 top20 over all available page summaries union read-page neighbors; reranked by BM25",
        "summary_sha256": hashlib.sha256(json.dumps(normalized, sort_keys=True, ensure_ascii=False).encode()).hexdigest(),
        "provenance_limit": "Fact filtering checks source-page membership and nonempty quotes only; factual correctness is not independently verified."}
    read, previous = sorted(initial), None

    def invoke(prompt: str, stage: str, pages: Sequence[int] | None = None) -> tuple[str, dict, list[int]]:
        if pages is None:
            content, ordered, hashes = prompt, [], []
        else:
            content, ordered, hashes = image_content(list(pages), prompt)
            ordered, hashes = list(ordered), list(hashes)
            if len(ordered) != len(set(ordered)) or set(ordered) != set(pages):
                raise ValueError("image_content changed requested PDF page IDs")
            if [row.get("page") for row in hashes] != ordered:
                raise ValueError("image hash mapping differs from ordered PDF pages")
            if any(not isinstance(row.get("sha256"), str) or not row["sha256"] for row in hashes):
                raise ValueError("missing original-page image hash")
        raw, record = call(content, stage, TOKEN_BUDGETS[stage], ordered, hashes)
        record = dict(record)
        record.update(stage=stage, raw=raw, pages=ordered, image_mapping=hashes,
                      max_tokens=TOKEN_BUDGETS[stage])
        trace["calls"].append(record)
        return raw, record, ordered

    stop_reason = "budget_exhausted"
    for round_no in range(1, rounds + 1):
        if len(read) >= page_count:
            stop_reason = "document_not_provided" if page_count == 0 else "all_document_pages_read"
            break
        prompt = grounding_prompt(policy, question, baseline_answer, read, previous, round_no)
        raw, grounding_call, read = invoke(prompt, "grounding", read)
        if round_no == 1:
            trace["initial_pages"] = list(read)
        state = parse_state(raw, read, previous)
        grounding_call.update(parse_valid=state["parse_valid"], parser_notes=state["parser_notes"])
        query = state["next_query"].strip() or question
        pool = candidate_pool(query, normalized, page_count, candidate_pages, read)
        entry: dict[str, Any] = {"round": round_no, "read_pages_before": list(read), "grounding": grounding_call,
            "state": state, "would_stop": state["sufficient"] is True,
            "query": query, "query_fallback_to_original": not bool(state["next_query"].strip()),
            "candidate_pool": pool}
        trace["rounds"].append(entry)
        previous = state
        if not pool["displayed"]:
            stop_reason = "candidate_pool_exhausted"
            entry.update(selected_pages=[], read_pages_after=list(read), no_selection_reason=stop_reason)
            break
        prompt = selection_prompt(question, query, state, read, pool["displayed"], new_pages)
        raw, selection_call, _ = invoke(prompt, "selection")
        selected = parse_selection(raw, pool["displayed"], new_pages)
        selection_call.update(parse_valid=selected["parse_valid"], parser_notes=selected["parser_notes"])
        read = sorted(set(read) | set(selected["selected_pages"]))
        entry.update(selection=selection_call, selection_result=selected,
                     selected_pages=selected["selected_pages"], read_pages_after=list(read))
    added = sorted(set(read) - set(initial))
    if len(read) >= page_count:
        stop_reason = "document_not_provided" if page_count == 0 else "all_document_pages_read"
    prompt = final_prompt(question, baseline_answer, read, added, previous, stop_reason)
    raw, final_call, read = invoke(prompt, "final", read)
    final = parse_final(raw, read, added, baseline_answer)
    final_call.update(parse_valid=final["parse_valid"], parser_notes=final["parser_notes"])
    trace.update(final=final, final_call=final_call, final_answer=final["answer"],
                 final_pages=read, new_pages=added, stop_reason=stop_reason,
                 completed_rounds=sum("selection" in row for row in trace["rounds"]),
                 revised=final["revised"], error=None)
    for index, entry in enumerate(trace["rounds"]):
        if not entry.get("selected_pages"):
            continue
        next_grounding = (trace["rounds"][index + 1]["grounding"]
                          if index + 1 < len(trace["rounds"]) else final_call)
        entry["selected_page_read_mapping"] = [
            row for row in next_grounding["image_mapping"] if row["page"] in entry["selected_pages"]]
        entry["selected_page_read_stage"] = next_grounding["stage"]
    return trace
