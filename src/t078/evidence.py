"""Question-only page selection and deterministic validation of count evidence."""

from collections import Counter
import hashlib
import math
import re
import unicodedata


PAGE_BUDGET = 8
WORD = re.compile(r"[^\W_]+", re.UNICODE)
STOP = set("a an and are as at be by can could did do does for from had has have how in is it many of on or page pages per should shown that the their there these this to was were what which will with would you document pdf figure table count number".split())
EXPLICIT_PAGES = re.compile(r"\b(?:on |of |in |from )?(?:physical )?pages?\s+(\d{1,3})(?:\s*(?:[-–—]|to|through)\s*(\d{1,3}))?\b", re.I)
NAMED_SCOPE = re.compile(r"\b(?:appendix|annex|chapter|section)\s+(?:[A-Z]\b|\d+(?:\.\d+)*)", re.I)
SECTION_HEADING = re.compile(r"^\s*((?:appendix|annex|chapter|section)\s+(?:[A-Z]|\d+(?:\.\d+)*))\s*[:|–—-]", re.I | re.M)


def words(value):
    value = unicodedata.normalize("NFKC", value.casefold()).replace("\u00ad", "")
    value = re.sub(r"\bfigs?\b", "figure", value)
    return WORD.findall(value)


def normalized(value):
    return " ".join(words(value))


def explicit_pages(question, total):
    pages = set()
    for match in EXPLICIT_PAGES.finditer(question):
        first, last = int(match[1]), int(match[2] or match[1])
        if 1 <= first <= last <= total and last - first < PAGE_BUDGET:
            pages.update(range(first, last + 1))
    return sorted(pages)


def choose_pages(question, doc_id, texts, cache):
    total = len(texts)
    if total <= PAGE_BUDGET:
        return list(range(1, total + 1)), "whole_document"

    tokens = [Counter(words(t)) for t in texts]
    query = set(words(question)) - STOP
    weight = {term: math.log(1 + total / (1 + sum(term in p for p in tokens))) for term in query}
    lexical = sorted(range(1, total + 1), key=lambda p: (
        -sum(weight[w] * math.log1p(tokens[p - 1][w]) for w in sorted(query)), p))
    key = hashlib.sha1(f"{doc_id}\n{question}".encode()).hexdigest()
    visual = [p for p in cache.get(key, []) if type(p) is int and 1 <= p <= total]
    pages = list(dict.fromkeys(explicit_pages(question, total) + lexical[:3] + visual[:3]))
    for page in tuple(pages):
        pages.extend(p for p in (page + 1, page - 1) if 1 <= p <= total and p not in pages)
    pages = list(dict.fromkeys(pages + lexical))
    return sorted(pages[:PAGE_BUDGET]), "lexical_visual" if visual else "lexical"


def count_value(value):
    return value if type(value) is int and value >= 0 else None


def format_valid(ledger):
    if not isinstance(ledger, dict):
        return False
    scope, checked, objects = (ledger.get(f) for f in ("scope", "checked_pages", "objects"))
    return (
        isinstance(scope, dict)
        and all(type(scope.get(f)) is int for f in ("first", "last"))
        and all(isinstance(scope.get(f), str) for f in ("start_quote", "end_quote"))
        and isinstance(checked, list) and all(type(p) is int for p in checked)
        and isinstance(objects, list) and all(
            isinstance(obj, dict) and type(obj.get("page")) is int
            and obj.get("identity") in ("named", "local")
            and obj.get("status") in ("confirmed", "uncertain")
            and all(isinstance(obj.get(f), str) and normalized(obj[f]) for f in ("key", "quote"))
            for obj in objects
        )
    )


def object_key(obj):
    key = normalized(obj["key"])
    return (obj["identity"], None if obj["identity"] == "named" else obj["page"], key)


def inspect_ledger(ledger, question, selected, texts, total):
    if not format_valid(ledger):
        return {"format_count": None, "source_count": None, "issues": ["format"], "keys": []}

    objects = ledger["objects"]
    confirmed = [o for o in objects if o["status"] == "confirmed"]
    keys = {object_key(o) for o in confirmed}
    issues = set()
    scope = ledger["scope"]
    first, last = scope["first"], scope["last"]
    scoped = set(range(first, last + 1)) if 1 <= first <= last <= total else set()
    checked = ledger["checked_pages"]
    selected = set(selected)
    normalized_texts = {p: normalized(s) for p, s in texts.items()}

    def occurs(quote, page):
        term = normalized(quote)
        text = normalized_texts.get(page, "")
        return bool(len(term) >= 4 and f" {term} " in f" {text} ")

    if not scoped or not scoped <= selected:
        issues.add("scope_pages_missing")
    if not set(checked) <= selected or len(checked) != len(set(checked)) or not scoped <= set(checked):
        issues.add("scope_not_checked")
    explicit = set(explicit_pages(question, total))
    if re.search(r"\bphysical pages?\s+\d", question, re.I) and not explicit <= scoped:
        issues.add("explicit_scope_missing")
    named_scope = NAMED_SCOPE.search(question)
    if named_scope:
        section = normalized(named_scope[0])
        if not occurs(scope["start_quote"], first) or f" {section} " not in f" {normalized(scope['start_quote'])} ":
            issues.add("named_scope_unsupported")
        for page in scoped & selected:
            headings = [normalized(h) for h in SECTION_HEADING.findall(texts.get(page, ""))]
            if any(h.split()[0] == section.split()[0] and h != section for h in headings):
                issues.add("competing_scope_heading")
    if first != 1 and not occurs(scope["start_quote"], first):
        issues.add("scope_start_unsupported")
    if last != total and not occurs(scope["end_quote"], last):
        issues.add("scope_end_unsupported")
    if selected != set(range(1, total + 1)) and first != 1:
        query = set(words(question)) - STOP
        if not (explicit and explicit <= scoped) and not query.intersection(words(scope["start_quote"])):
            issues.add("scope_not_tied_to_question")
    if not keys:
        issues.add("no_positive_source_anchor")
    if any(object_key(o) not in keys for o in objects if o["status"] == "uncertain"):
        issues.add("unresolved_object")

    quotes = {}
    for obj in confirmed:
        page, quote, key = obj["page"], obj["quote"], object_key(obj)
        if page not in scoped or not occurs(quote, page):
            issues.add("object_source_unmatched")
        if key[0] == "named" and f" {key[2]} " not in f" {normalized(quote)} ":
            issues.add("identity_source_unmatched")
        location = (page, normalized(quote))
        if location in quotes and quotes[location] != key:
            issues.add("shared_anchor_for_distinct_objects")
        quotes[location] = key

    return {
        "format_count": len(keys), "source_count": len(keys) if not issues else None,
        "issues": sorted(issues), "keys": sorted({k[2] for k in keys}),
        "scope": [first, last], "page_checks": len(checked),
    }
