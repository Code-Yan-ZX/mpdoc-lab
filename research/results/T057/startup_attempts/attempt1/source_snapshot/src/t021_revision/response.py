"""Independent T021 terminal parser v2; no judge labels or document facts used.

Analysis tags are tracked as a stack.  A complete terminal outside analysis is
accepted only when its suffix is whitespace or numeric page-assessment tags.
The one missing-scratchpad-close recovery additionally requires an observed
``finish_reason='stop'`` and a single, line-anchored terminal at the end.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import re

PARSER_VERSION = "t021_terminal_v2"
ANALYSIS = {"scratchpad", "think"}
TERMINALS = {"answer", "not_answerable"}
NAVIGATION = {"query_update", "visual_query"}
PAGE_TAGS = {"useful_pages", "irrelevant_pages"}
PROTOCOL = ANALYSIS | TERMINALS | NAVIGATION | PAGE_TAGS | {"notes"}
TAG = re.compile(r"<\s*(/?)\s*(" + "|".join(sorted(PROTOCOL)) + r")\s*>", re.I)
FENCE = re.compile(r"\A```(?:json)?[ \t]*\n(.*?)\n```\Z", re.I | re.S)


def _result(answer="", response_type="missing_terminal", *, repair=None, reason):
    return {"answer": answer, "status": "success" if answer else "missing_terminal",
            "response_type": response_type, "repair": repair, "reason": reason}


def _structured(text, finish_reason):
    """Return None only when text is not a complete JSON document."""
    candidate = text.strip()
    fence = FENCE.fullmatch(candidate)
    if fence:
        candidate = fence.group(1).strip()
    try:
        value = json.loads(candidate)
    except (ValueError, TypeError):
        return None
    if not isinstance(value, dict):
        return _result(reason="json_without_terminal_field")
    for field in ("prediction", "final_answer"):
        answer = value.get(field)
        valid = isinstance(answer, str) or type(answer) is int or (type(answer) is float and math.isfinite(answer))
        if valid and str(answer).strip():
            reason = "complete_json_terminal" + ("_in_length_response" if finish_reason == "length" else "")
            return _result(str(answer).strip(), "json_" + field, reason=reason)
    return _result(reason="json_without_terminal_field")


def _recover_json_analysis(text, finish_reason):
    """Recognize only an analysis-string + final-scalar object, lexically.

    Analysis may contain raw whitespace controls or unescaped quotation marks;
    its closing quote must introduce the one final field consuming the complete
    object suffix. Escaped quotes remain inside analysis. Other object fields,
    malformed final values, duplicate fields and trailing content are rejected.
    """
    if finish_reason != "stop":
        return None
    candidate = text.strip()
    fence = FENCE.fullmatch(candidate)
    if fence:
        candidate = fence.group(1).strip()
    if not candidate.startswith("{") or not candidate.endswith("}"):
        return None
    decoder = json.JSONDecoder()

    def whitespace(position):
        while position < len(candidate) and candidate[position] in " \t\r\n":
            position += 1
        return position

    def key_at(position):
        position = whitespace(position)
        if position >= len(candidate) or candidate[position] != '"':
            return None
        try:
            key, end = decoder.raw_decode(candidate, position)
        except ValueError:
            return None
        end = whitespace(end)
        if not isinstance(key, str) or end >= len(candidate) or candidate[end] != ":":
            return None
        return key, whitespace(end + 1)

    first = key_at(1)
    if not first or first[0] != "analysis" or candidate[first[1]:first[1] + 1] != '"':
        return None
    position = first[1] + 1
    while position < len(candidate):
        char = candidate[position]
        if char == "\\":
            if position + 1 >= len(candidate):
                return None
            escape = candidate[position + 1]
            if escape == "u":
                if not re.fullmatch(r"[0-9a-fA-F]{4}", candidate[position + 2:position + 6]):
                    return None
                position += 6
            elif escape in '"\\/bfnrt':
                position += 2
            else:
                return None
            continue
        if ord(char) < 32 and char not in "\r\n\t":
            return None
        if char == '"':
            after = whitespace(position + 1)
            if after < len(candidate) and candidate[after] == ",":
                after = whitespace(after + 1)
            next_key = key_at(after)
            if next_key:
                if next_key[0] not in ("prediction", "final_answer"):
                    return None
                try:
                    value, end = decoder.raw_decode(candidate, next_key[1])
                except ValueError:
                    return None
                valid = isinstance(value, str) or type(value) is int or (type(value) is float and math.isfinite(value))
                if not valid or not str(value).strip() or candidate[whitespace(end):] != "}":
                    return None
                return _result(str(value).strip(), "json_" + next_key[0],
                               repair="json_analysis_lexical", reason="recovered_final_field_after_malformed_analysis")
        # A quote without a structurally valid field boundary remains opaque
        # analysis text, rather than switching to a guessed outer-object depth.
        position += 1
    return None


@dataclass
class AnalysisView:
    clean: str
    spans: list[tuple[int, int]]
    stack: list[str]
    analysis_tokens: list
    repair: str | None = None
    error: str | None = None


def _analysis_view(raw):
    tokens = [match for match in TAG.finditer(raw) if match.group(2).lower() in ANALYSIS]
    # Once the remaining suffix is a complete JSON document, XML-like strings
    # in that document are data, including its analysis field. Do not lex them.
    for index, match in enumerate(tokens):
        if match.group(1) and _structured(raw[match.end():], None) is not None:
            tokens = tokens[:index + 1]
            break
    single_scratchpad_mismatch = (
        len(tokens) >= 2 and not tokens[0].group(1) and tokens[0].group(2).lower() == "scratchpad"
        and tokens[1].group(1) and tokens[1].group(2).lower() == "think"
        and not raw[:tokens[0].start()].strip()
        and not any(not token.group(1) and token.group(2).lower() == "think" for token in tokens))
    stack, spans = [], []
    outer_start = None
    repair = None
    error = None
    for match in tokens:
        tag = match.group(2).lower()
        if not match.group(1):
            if not stack:
                outer_start = match.start()
            stack.append(tag)
        elif not stack:
            error = "unmatched_analysis_close"
            break
        elif tag == stack[-1] or (single_scratchpad_mismatch and match.start() == tokens[1].start()
                                 and stack == ["scratchpad"] and tag == "think"):
            if tag != stack[-1]:
                repair = "scratchpad_think_close"
            stack.pop()
            if not stack:
                spans.append((outer_start, match.end()))
                outer_start = None
        else:
            error = "mismatched_analysis_close"
            break
    if stack and outer_start is not None:
        spans.append((outer_start, len(raw)))
    clean = list(raw)
    for start, end in spans:
        # Keep positions and newlines, including line-anchor evidence, intact.
        for index in range(start, end):
            if clean[index] != "\n":
                clean[index] = " "
    return AnalysisView("".join(clean), spans, stack, tokens, repair, error)


def _page_value(text):
    value = text.strip()
    if value.startswith("[") or value.endswith("]"):
        if not (value.startswith("[") and value.endswith("]")):
            return False
        value = value[1:-1].strip()
    if not value:
        return True
    if not re.fullmatch(r"\d+(?:\s*[,，]\s*\d+)*", value):
        return False
    return all(int(part.strip()) > 0 for part in re.split("[,，]", value))


def _footer_only(text):
    rest, seen = text.strip(), set()
    while rest:
        match = re.match(r"<(useful_pages|irrelevant_pages)>(.*?)</\1>", rest, re.I | re.S)
        if not match or match.group(1).lower() in seen or not _page_value(match.group(2)):
            return False
        seen.add(match.group(1).lower())
        rest = rest[match.end():].strip()
    return True


def _terminal_nodes(clean):
    active = None
    nodes = []
    navigation = False
    for match in TAG.finditer(clean):
        closing, tag = bool(match.group(1)), match.group(2).lower()
        if tag in TERMINALS:
            if not closing:
                if active is not None:
                    return [], "nested_terminal"
                active = (tag, match.start(), match.end())
            else:
                if active is None or active[0] != tag:
                    return [], "unmatched_terminal_close"
                body = clean[active[2]:match.start()].strip()
                if not body:
                    return [], "empty_terminal"
                nodes.append((tag, active[1], match.end(), body))
                active = None
        elif active is not None:
            return [], "protocol_tag_inside_terminal"
        elif tag in NAVIGATION or tag == "notes":
            navigation = True
    if active is not None:
        return [], "unclosed_terminal"
    if len(nodes) > 1:
        return [], "multiple_terminals"
    if navigation:
        return [], "navigation_only" if not nodes else "navigation_with_terminal"
    return nodes, None


def _recover_single_scratchpad(raw, view, finish_reason):
    if finish_reason != "stop":
        return _result(reason="unclosed_analysis_requires_stop")
    if (view.stack != ["scratchpad"] or len(view.analysis_tokens) != 1
            or view.analysis_tokens[0].group(1) or raw[:view.analysis_tokens[0].start()].strip()):
        return _result(reason="unclosed_nested_or_repeated_analysis")
    terminals = [match for match in TAG.finditer(raw) if match.group(2).lower() in TERMINALS]
    if (len(terminals) != 2 or terminals[0].group(1) or not terminals[1].group(1)
            or terminals[0].group(2).lower() != terminals[1].group(2).lower()):
        return _result(reason="unclosed_analysis_without_single_terminal")
    opening, closing = terminals
    if raw[:opening.start()].rsplit("\n", 1)[-1].strip():
        return _result(reason="terminal_not_line_anchored")
    body = raw[opening.end():closing.start()].strip()
    if not body or TAG.search(body):
        return _result(reason="invalid_recovery_terminal_body")
    if any(match.group(2).lower() in NAVIGATION | {"notes"} for match in TAG.finditer(raw)):
        return _result(reason="navigation_in_unclosed_analysis")
    if not _footer_only(raw[closing.end():]):
        return _result(reason="content_after_recovery_terminal")
    return _result(body, opening.group(2).lower(), repair="close_single_scratchpad_before_terminal",
                   reason="recovered_line_anchored_terminal_suffix")


def extract_final(raw, *, finish_reason=None):
    """Extract one explicit final, with auditable structure-only failure reasons.

    A complete final may survive a ``length`` finish when the final itself is
    closed and has no later analysis. Missing-analysis-close recovery requires
    an explicit ``stop``; absence of transport metadata never implies stop.
    """
    if raw is None or raw == "":
        return _result(reason="empty_response")
    if not isinstance(raw, str):
        return _result(reason="non_string_response")
    structured = _structured(raw, finish_reason)
    if structured is not None:
        return structured
    recovered_json = _recover_json_analysis(raw, finish_reason)
    if recovered_json is not None:
        return recovered_json
    view = _analysis_view(raw)
    if view.error:
        return _result(repair=view.repair, reason=view.error)
    if view.stack:
        return _recover_single_scratchpad(raw, view, finish_reason)
    structured = _structured(view.clean, finish_reason)
    if structured is not None:
        first_content = len(view.clean) - len(view.clean.lstrip())
        if any(end > first_content for _, end in view.spans):
            return _result(repair=view.repair, reason="analysis_after_structured_terminal")
        structured["repair"] = view.repair
        return structured
    if view.clean.lstrip().startswith(("{", "[", "```")):
        return _result(response_type="malformed_json", repair=view.repair, reason="malformed_structured_response")
    nodes, error = _terminal_nodes(view.clean)
    if error or not nodes:
        return _result(repair=view.repair, reason=error or "no_terminal_outside_analysis")
    tag, start, end, body = nodes[0]
    if any(span_end > start for _, span_end in view.spans):
        return _result(repair=view.repair, reason="analysis_inside_or_after_terminal")
    if not _footer_only(view.clean[end:]):
        return _result(repair=view.repair, reason="content_after_terminal")
    reason = "complete_terminal_in_length_response" if finish_reason == "length" else "complete_terminal"
    return _result(body, tag, repair=view.repair, reason=reason)


def postprocess_answer(raw, *, finish_reason=None):
    """Legacy two-value ABI, retaining explicit query-update/notes messages."""
    parsed = extract_final(raw, finish_reason=finish_reason)
    if parsed["status"] == "success":
        kind = "answer" if parsed["response_type"].startswith("json_") else parsed["response_type"]
        return parsed["answer"], kind
    if not isinstance(raw, str) or _structured(raw, finish_reason) is not None:
        return "", "missing_terminal"
    view = _analysis_view(raw)
    if view.error or view.stack:
        return "", "missing_terminal"
    if view.clean.lstrip().startswith(("{", "[", "```")):
        return "", "missing_terminal"
    matches = list(re.finditer(r"<(visual_query|query_update)>(.*?)</\1>", view.clean, re.I | re.S))
    if len(matches) != 1:
        return "", "missing_terminal"
    match = matches[0]
    query = match.group(2).strip()
    if not query or TAG.search(query) or any(m.group(2).lower() in TERMINALS for m in TAG.finditer(view.clean)):
        return "", "missing_terminal"
    if match.group(1).lower() == "query_update":
        notes = list(re.finditer(r"<notes>(.*?)</notes>", view.clean, re.I | re.S))
        return (query, notes[0].group(1).strip() if len(notes) == 1 else ""), "query_update"
    return query, "visual_query"
