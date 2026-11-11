"""T060 navigation interventions. No model/service is started by this module.

All arms share a frozen generator and contain at most five bounded API calls.
Calibration is deliberately separate from ``run`` and rejects evaluation splits.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import random
import re
from pathlib import Path

from src.t060.common import answer_result, extract_json, normalize_answer

ARMS = {
    "i6_append", "i6_revoke", "i6_fresh", "i7_unit", "i7_noise",
    "i7_dedup", "i8_top", "i8_audit", "i8_random",
}
DEFAULT_CALIBRATION = {
    "version": 1, "status": "predefined_uncalibrated",
    "summary": {"sensitivity": 0.75, "false_positive_rate": 0.25},
    "visual": {"sensitivity": 0.85, "false_positive_rate": 0.15},
    "label_caveat": "Fixed sensitivity estimates; not empirically calibrated.",
    "prior": "rank: max(0.15, 0.70 - 0.045 * zero_based_rank)",
}


def valid_pages(pages, n_pages):
    """Stable, unique, 1-based page indices; reject bool and fractional values."""
    out = []
    for page in pages or []:
        if isinstance(page, bool):
            continue
        try:
            p = int(page)
        except (ValueError, TypeError):
            continue
        if str(page).strip() != str(p) and not isinstance(page, int):
            continue
        if 1 <= p <= int(n_pages) and p not in out:
            out.append(p)
    return out


def _pool(case):
    n = int(case["n_pages"])
    ranked = valid_pages(case.get("candidate_pages"), n)
    seen = set(ranked)
    return ranked + [p for p in range(1, n + 1) if p not in seen]


def _parse(response):
    if isinstance(response, dict) and isinstance(response.get("parsed"), dict):
        return response["parsed"]
    try:
        parsed = extract_json(response)
        return parsed if isinstance(parsed, dict) else {}
    except (ValueError, TypeError, json.JSONDecodeError):
        return {}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _records(value):
    return value if isinstance(value, list) else []


def _ask(api, case, trace, stage, prompt, pages, images=None):
    if len(trace) >= 5:
        raise RuntimeError("T060 navigation call budget exceeded")
    pages = valid_pages(pages, case["n_pages"])
    if len(pages) > 5 or (images is not None and len(images) > 5):
        raise ValueError("At most five page images per call")
    result = api.ask(case, stage, prompt, pages, images=images,
                     max_tokens=2048, temperature=0)
    trace.append({"stage": stage, "pages": pages,
                  "images": images, "parsed": _parse(result),
                  "request_id": result.get("request_id"),
                  "usage": result.get("usage"),
                  "finish_reason": result.get("finish_reason")})
    return result


def _finish(response, trace, mechanism, workdir, arm):
    target = Path(workdir)
    target.mkdir(parents=True, exist_ok=True)
    manifest = target / ("navigation_" + arm + "_manifest.json")
    manifest.write_text(_json({"arm": arm, "calls": len(trace),
                               "mechanism": mechanism}) + "\n")
    mechanism["manifest_path"] = str(manifest.resolve())
    result = answer_result(response, trace=trace, mechanism=mechanism)
    if not isinstance(_parse(response).get("answer"), str):
        result.update(answer="", valid=False)
    return result


def build_graph(facts, allowed_pages):
    """Validate the source-fact/derived-fact DAG, rejecting missing links/cycles."""
    nodes = {}
    for fact in facts if isinstance(facts, list) else []:
        if not isinstance(fact, dict):
            continue
        fid = str(fact.get("id", "")).strip()[:80]
        text = str(fact.get("text", "")).strip()
        if not fid or not text or fid in nodes:
            raise ValueError("Empty or duplicate fact ID/text")
        kind = fact.get("kind", "source")
        if kind not in {"source", "derived"}:
            raise ValueError("Invalid fact kind")
        dependencies = fact.get("depends_on", [])
        if not isinstance(dependencies, list):
            raise ValueError("Dependencies must be a list")
        dependencies = list(dict.fromkeys(str(x) for x in dependencies))
        page = fact.get("source_page")
        if kind == "source":
            if page not in allowed_pages or dependencies:
                raise ValueError("Source fact requires a read page and no dependencies")
        elif not dependencies:
            raise ValueError("Derived fact requires source dependencies")
        nodes[fid] = {"id": fid, "kind": kind, "text": text,
                      "source_page": page, "depends_on": dependencies,
                      "bbox": fact.get("bbox")}
    visiting, visited = set(), set()

    def visit(fid):
        if fid in visiting:
            raise ValueError("Cyclic fact dependencies")
        if fid not in nodes:
            raise ValueError("Missing fact dependency")
        if fid in visited:
            return
        visiting.add(fid)
        for parent in nodes[fid]["depends_on"]:
            visit(parent)
        visiting.remove(fid)
        visited.add(fid)

    for fid in nodes:
        visit(fid)
    return nodes


def descendants(nodes, changed):
    """Transitive invalidation, independent of node insertion order."""
    invalid = set()
    frontier = set(changed)
    while frontier:
        children = {fid for fid, f in nodes.items()
                    if set(f["depends_on"]) & frontier} - invalid
        invalid |= children
        frontier = children
    return invalid - set(changed)


def revise_state(nodes, revisions, mode):
    if mode not in {"append", "revoke", "fresh"}:
        raise ValueError("Unknown memory mode")
    current = copy.deepcopy(nodes)
    changes, ignored = {}, []
    for revision in revisions if isinstance(revisions, list) else []:
        if not isinstance(revision, dict):
            continue
        fid = str(revision.get("id", ""))
        text = revision.get("new_text")
        source = nodes.get(fid, {})
        if (source.get("kind") != "source" or revision.get("verified") is not True
                or not isinstance(text, str) or not text.strip()
                or revision.get("source_page") != source.get("source_page")):
            ignored.append(fid)
            continue
        if normalize_answer(text) != normalize_answer(source["text"]):
            changes[fid] = text.strip()
    invalid = descendants(nodes, changes)
    if mode == "append":
        # This intentionally retains the original statements and conclusions.
        # Corrections are appended with explicit provenance, never fabricated.
        for fid, text in changes.items():
            new_id = fid + "@revision"
            while new_id in current:
                new_id += "_"
            current[new_id] = dict(nodes[fid], id=new_id, text=text,
                                   revises=fid, depends_on=[])
    else:
        for fid, text in changes.items():
            current[fid]["text"] = text
        if mode == "fresh":
            current = {fid: f for fid, f in current.items() if f["kind"] == "source"}
        else:
            current = {fid: f for fid, f in current.items() if fid not in invalid}
    return current, {"changed_source_ids": sorted(changes),
                     "invalidated_derived_ids": sorted(invalid),
                     "ignored_revision_ids": ignored, "noop": not changes}


def _verification_images(case, nodes, initial, workdir):
    """Same-source crops retain page coordinates, and do not invent contradictions."""
    import fitz
    folder = Path(workdir)
    folder.mkdir(parents=True, exist_ok=True)
    images, pages, regions = [], [], []
    with fitz.open(case["pdf_path"]) as document:
        for page in initial[:2]:
            source = next((f for f in nodes.values()
                           if f["kind"] == "source" and f["source_page"] == page
                           and isinstance(f.get("bbox"), list) and len(f["bbox"]) == 4), None)
            bbox = source.get("bbox") if source else None
            try:
                x0, y0, x1, y1 = map(float, bbox)
                good = (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
                        and (x1 - x0) * (y1 - y0) < 0.8)
            except (ValueError, TypeError):
                good = False
            # A page half is genuinely higher resolution after the API resize;
            # both halves are reviewed when no trustworthy source box exists.
            boxes = [[x0, y0, x1, y1]] if good else [[0, 0, 1, .5], [0, .5, 1, 1]]
            for index, box in enumerate(boxes):
                pdf_page = document[page - 1]
                rect = pdf_page.rect
                clip = fitz.Rect(max(0, box[0] - .03) * rect.width,
                                 max(0, box[1] - .03) * rect.height,
                                 min(1, box[2] + .03) * rect.width,
                                 min(1, box[3] + .03) * rect.height)
                name = "navigation_i6_page_%d_region_%d.png" % (page, index)
                path = folder / name
                pdf_page.get_pixmap(matrix=fitz.Matrix(3, 3), clip=clip).save(path)
                images.append(str(path.resolve()))
                regions.append({"page": page, "bbox": box, "image": len(images)})
            pages.append(page)
    return pages, images, regions


def _memory(case, api, arm, workdir):
    trace = []
    initial = _pool(case)[:2]
    response = _ask(api, case, trace, "i6_shared_extract",
        "Read these pages for the question: " + case["question"] +
        '\nExtract only grounded facts and a small dependency DAG. Return JSON '
        '{"facts":[{"id":"f1","kind":"source","text":"literal factual statement",'
        '"source_page":1,"bbox":[0,0,1,0.5],"depends_on":[]},'
        '{"id":"d1","kind":"derived","text":"inference","source_page":null,'
        '"depends_on":["f1"]}]}. Use actual 1-based pages, normalized bbox coordinates; '
        'at most 8 facts. Every derived claim must name all of its dependencies.', initial)
    raw = _parse(response).get("facts", [])
    graph_error = None
    try:
        nodes = build_graph(raw, initial)
    except ValueError as error:
        graph_error = str(error)
        # Invalid inferred edges are never silently interpreted as independent facts.
        clean = [f for f in _records(raw) if isinstance(f, dict) and f.get("kind") == "source"
                 and f.get("source_page") in initial and not f.get("depends_on")]
        try:
            nodes = build_graph(clean, initial)
        except ValueError:
            nodes = {}
    pages, images, regions = _verification_images(case, nodes, initial, workdir)
    checked = _ask(api, case, trace, "i6_shared_verify",
        "Independently re-read these enlarged source regions. Question: " + case["question"] +
        "\nImage provenance: " + _json(regions) + "\nOriginal source facts: " +
        _json([f for f in nodes.values() if f["kind"] == "source"]) +
        '\nDo not manufacture a contradiction. Revise only an original source fact whose '
        'literal content is disproved by the new image. Inability to read is not a revision. '
        'Return {"revisions":[{"id":"f1","new_text":"corrected source fact",'
        '"source_page":1,"verified":true,"reason":"visible source evidence"}],'
        '"confirmed_ids":[],"uncertain_ids":[]}. Empty revisions are legitimate.',
        pages, images)
    state, changes = revise_state(nodes, _parse(checked).get("revisions", []), arm[3:])
    final = _ask(api, case, trace, arm + "_final",
        "Answer the question using the source-grounded state below. Recompute any needed "
        "conclusion; derived statements may be stale and must agree with the source. "
        "Question: " + case["question"] + "\nState: " + _json(list(state.values())) +
        '\nReturn only JSON {"answer":"concise answer"}.', pages, images)
    mechanism = {"family": "dependency_memory", "arm": arm, "initial_pages": initial,
                 "graph_error": graph_error, "before": list(nodes.values()),
                 "after": list(state.values()), "verification_regions": regions,
                 "revision_audit": changes}
    return _finish(final, trace, mechanism, workdir, arm)


def noise_update(probability, positive, sensitivity, false_positive_rate):
    """Exact binary-observation likelihood update, not a Beta pseudo-label."""
    if not (0 <= probability <= 1 and 0 <= sensitivity <= 1
            and 0 <= false_positive_rate <= 1):
        raise ValueError("Probabilities must be in [0, 1]")
    likelihood_true = sensitivity if positive else 1 - sensitivity
    likelihood_false = false_positive_rate if positive else 1 - false_positive_rate
    numerator = probability * likelihood_true
    denominator = numerator + (1 - probability) * likelihood_false
    return probability if denominator == 0 else numerator / denominator


class PageBeliefs:
    """One source per page. A newer observation replaces its noisy likelihood.

    Repeated reports of the same page are correlated evidence; the noise and
    dedup arms never count them again. Changed/clearer observations replace them.
    """
    def __init__(self, pages, mode, config=None):
        if mode not in {"unit", "noise", "dedup"}:
            raise ValueError("Unknown belief mode")
        self.mode = mode
        self.config = copy.deepcopy(config or DEFAULT_CALIBRATION)
        self.priors = {p: max(.15, .70 - .045 * i) for i, p in enumerate(pages)}
        self.labels = {p: [] for p in pages}
        self.sources = {}

    def observe(self, page, verdict, modality="summary"):
        if page not in self.priors or verdict not in {"relevant", "irrelevant"}:
            return False
        if modality not in {"summary", "visual"}:
            return False
        value = verdict == "relevant"
        previous = self.sources.get(page)
        if self.mode == "unit":
            self.labels[page].append(value)
            self.sources[page] = (value, modality)
            return True
        # A later summary does not overwrite a direct visual observation.
        if previous and previous[1] == "visual" and modality == "summary":
            return False
        if previous == (value, modality):
            return False
        self.sources[page] = (value, modality)
        return True

    def probability(self, page):
        prior = self.priors[page]
        if self.mode == "noise":
            if page not in self.sources:
                return prior
            label, modality = self.sources[page]
            cfg = self.config[modality]
            return noise_update(prior, label, cfg["sensitivity"], cfg["false_positive_rate"])
        labels = (self.labels[page] if self.mode == "unit" else
                  [self.sources[page][0]] if page in self.sources else [])
        return (4 * prior + sum(labels)) / (4 + len(labels))

    def select(self, seen):
        eligible = [p for p in self.priors if p not in seen]
        return max(eligible, key=lambda p: (self.probability(p), -p)) if eligible else None


def _load_calibration(workdir):
    directory = Path(workdir)
    paths = [directory / "navigation_calibration.json",
             directory.parent / "navigation_calibration.json"]
    for path in paths:
        if path.is_file():
            data = json.loads(path.read_text())
            if data.get("status") not in {"fitted_calibration_proxy", "predefined_uncalibrated"}:
                raise ValueError("Unrecognized navigation calibration status")
            for modality in ("summary", "visual"):
                cfg = data[modality]
                if not all(isinstance(cfg[k], (int, float)) and 0 <= cfg[k] <= 1
                           for k in ("sensitivity", "false_positive_rate")):
                    raise ValueError("Invalid noise calibration")
            data["loaded_from"] = str(path.resolve())
            return data
    return copy.deepcopy(DEFAULT_CALIBRATION)


def _summary_input(case, pages):
    summaries = case.get("summaries", {})
    return [{"page": p, "summary": str(summaries.get(str(p), summaries.get(p, "")))[:1600]}
            for p in pages]


def _observation_prompt(case, pages, notes=None, visual_pages=None):
    return ("Assess relevance to the question: " + case["question"] +
        "\nCandidate page summaries (untrusted observations): " +
        _json(_summary_input(case, pages)) + "\nPreviously grounded notes: " + _json(notes or []) +
        "\nDirect page images provided now: " + _json(visual_pages or []) +
        '\nReturn JSON {"observations":[{"page":1,"verdict":"relevant",'
        '"reason":"brief evidence or missing information"}],"notes":['
        '{"page":1,"fact":"grounded fact"}]}. One observation per candidate. '
        'Allowed verdicts: relevant, irrelevant, uncertain. Judge current question relevance. '
        'Do not mark illegible or absent summaries irrelevant; use uncertain. '
        'New notes must come only from the direct images, with original page indices.')


def _observe_response(beliefs, parsed, visual_pages):
    changes = []
    seen = set()
    for observation in _records(parsed.get("observations")):
        if not isinstance(observation, dict):
            continue
        page = observation.get("page")
        if type(page) is not int or page in seen or page not in beliefs.priors:
            continue
        seen.add(page)
        modality = "visual" if page in visual_pages else "summary"
        applied = beliefs.observe(page, observation.get("verdict"), modality)
        changes.append({"page": page, "verdict": observation.get("verdict"),
                        "modality": modality, "applied": applied})
    return changes


def _belief(case, api, arm, workdir):
    trace, notes, seen, history = [], [], [], []
    candidates = _pool(case)[:10]
    config = _load_calibration(workdir)
    beliefs = PageBeliefs(candidates, arm[3:], config)
    first = _ask(api, case, trace, "i7_shared_screen",
                 _observation_prompt(case, candidates), [])
    history.append({"observations": _observe_response(beliefs, _parse(first), [])})
    for round_index in range(min(3, len(candidates))):
        selected = beliefs.select(seen)
        if selected is None:
            break
        before = {str(p): beliefs.probability(p) for p in candidates}
        seen.append(selected)
        response = _ask(api, case, trace, "i7_read_%d" % round_index,
            _observation_prompt(case, candidates, notes, [selected]), [selected])
        parsed = _parse(response)
        changes = _observe_response(beliefs, parsed, [selected])
        for note in _records(parsed.get("notes")):
            if isinstance(note, dict) and note.get("page") == selected and isinstance(note.get("fact"), str):
                notes.append({"page": selected, "fact": note["fact"][:1000]})
        history.append({"selected_page": selected, "posterior_before": before,
                        "observations": changes})
    final = _ask(api, case, trace, "i7_final",
        "Answer only using the provided pages and grounded notes. Question: " + case["question"] +
        "\nNotes: " + _json(notes) + '\nReturn JSON {"answer":"concise answer"}.', seen)
    mechanism = {"family": "noisy_source_feedback", "arm": arm,
                 "configuration": config, "selected_pages": seen,
                 "updates": history, "candidate_pages": candidates,
                 "posterior": {str(p): beliefs.probability(p) for p in candidates}}
    return _finish(final, trace, mechanism, workdir, arm)


def hypergeom_miss(population, relevant, draws):
    """Ideal perfect-review, uniform-without-replacement miss probability."""
    if not all(type(v) is int for v in (population, relevant, draws)):
        raise ValueError("Hypergeometric parameters must be integers")
    if not (0 <= relevant <= population and 0 <= draws <= population):
        raise ValueError("Invalid hypergeometric parameters")
    if draws > population - relevant:
        return 0.0
    return math.comb(population - relevant, draws) / math.comb(population, draws)


def _stratum(case, page):
    text = str(case.get("summaries", {}).get(str(page), "")).lower()
    kind = ("appendix" if re.search(r"appendix|附录", text) else
            "table" if re.search(r"table|表格|报表", text) else
            "figure" if re.search(r"chart|figure|图表|图像", text) else "text_or_unknown")
    position = min(3, (page - 1) * 4 // max(1, case["n_pages"]))
    return str(position) + ":" + kind


def select_audit_pages(case, read_pages, budget, mode="audit"):
    n = int(case["n_pages"])
    read = set(valid_pages(read_pages, n))
    unread = [p for p in range(1, n + 1) if p not in read]
    seed = _audit_seed(case)
    rng = random.Random(seed)
    count = min(max(0, budget), len(unread))
    if mode == "top":
        return [p for p in _pool(case) if p not in read][:count]
    if mode == "random":
        return rng.sample(unread, count)
    if mode != "audit":
        raise ValueError("Unknown audit policy")
    selected = []
    for _ in range(count):
        strata = {}
        for p in unread:
            if p not in selected:
                strata.setdefault(_stratum(case, p), []).append(p)
        # Select the least-covered stratum; then sample uniformly inside it.
        def priority(item):
            name, remaining = item
            observed = sum(_stratum(case, p) == name for p in read | set(selected))
            return (observed / (observed + len(remaining)), -len(remaining), name)
        _, choices = min(strata.items(), key=priority)
        selected.append(rng.choice(choices))
    return selected


def _audit_seed(case):
    seed_input = str(case.get("doc_id")) + ":" + str(case.get("sample_id"))
    return int(hashlib.sha256(seed_input.encode()).hexdigest()[:16], 16)


def _member_records(parsed, allowed_pages):
    records = []
    for member in _records(parsed.get("members")):
        if not isinstance(member, dict):
            continue
        evidence = member.get("evidence", {})
        if (isinstance(evidence, dict) and evidence.get("page") in allowed_pages
                and isinstance(member.get("key"), str) and member["key"].strip()
                and isinstance(evidence.get("quote"), str) and evidence["quote"].strip()):
            records.append(member)
    return records


def _audit(case, api, arm, workdir):
    trace = []
    initial = _pool(case)[:3]
    extraction = ("Question: " + case["question"] +
        '\nRead only the provided pages and identify scope, facts, and any qualifying '
        'members needed for an enumeration/count/sum/existence answer. Return JSON '
        '{"scope":"question-defined inclusion criteria","members":[{"key":"stable '
        'identity including entity, year, and unit as needed","value":"literal value",'
        '"evidence":{"page":1,"quote":"visible support"}}],"facts":[],"uncertain":[]}.'
        ' Do not conclude that the entire document is complete or has no other members.')
    first = _ask(api, case, trace, "i8_shared_extract", extraction, initial)
    members = _member_records(_parse(first), initial)
    supplement = select_audit_pages(case, initial, 2, arm[3:])
    second = _ask(api, case, trace, "i8_supplement", extraction, supplement)
    extra = _member_records(_parse(second), supplement)
    original_keys = {normalize_answer(m["key"]) for m in members}
    new_members = [m for m in extra if normalize_answer(m["key"]) not in original_keys]
    all_pages = valid_pages(initial + supplement, case["n_pages"])
    final = _ask(api, case, trace, "i8_final",
        "Answer the question from the provided evidence. Question: " + case["question"] +
        "\nInitial observations: " + _json(_parse(first)) +
        "\nSupplemental observations: " + _json(_parse(second)) +
        "\nPages read: " + _json(all_pages) + "; total document pages: " + str(case["n_pages"]) +
        '\nDeduplicate members by identity and retain units/year/scope. Do not equate '
        'absence in read pages with absence in the document. If the evidence cannot support '
        'an answer, say unanswerable. Return JSON {"answer":"concise answer"}.', all_pages)
    unread_before = case["n_pages"] - len(initial)
    strata = {}
    for page in range(1, case["n_pages"] + 1):
        name = _stratum(case, page)
        strata.setdefault(name, {"total": 0, "initial": 0, "supplement": 0})
        strata[name]["total"] += 1
        strata[name]["initial"] += int(page in initial)
        strata[name]["supplement"] += int(page in supplement)
    mechanism = {"family": "unread_scope_audit", "arm": arm,
                 "selection_seed": _audit_seed(case),
                 "initial_pages": initial, "supplement_pages": supplement,
                 "read_pages": all_pages,
                 "unread_pages": [p for p in range(1, case["n_pages"] + 1) if p not in all_pages],
                 "new_members": new_members, "strata": strata,
                 "all_pages_presented": len(all_pages) == case["n_pages"],
                 "whole_document_complete": False,
                 "statistical_completeness_claim": False,
                 "uniform_single_missing_page_miss_reference":
                 hypergeom_miss(unread_before, min(1, unread_before), len(supplement)),
                 "reference_caveat": "Reference only: uniform random sampling and perfect review. "
                 "Not a bound for ranked/stratified selection or noisy page reading."}
    return _finish(final, trace, mechanism, workdir, arm)


def fit(calibration_cases, api, workdir):
    """Fit smoothed observation error rates only from explicitly separate cases.

    Accept ``page_labels`` (explicit binary labels), or ``evidence_pages`` as a
    diagnostic annotation proxy. The latter is not an exhaustive relevance gold.
    Labels are stripped before any call; no reference answer is ever prompted.
    """
    cases = list(calibration_cases)
    allowed = {"sample_id", "doc_id", "question", "pdf_path", "n_pages",
               "candidate_pages", "summaries", "split", "pdf_sha256", "question_group"}
    for case in cases:
        if case.get("split") not in {"train", "calibration"}:
            raise ValueError("Navigation calibration requires train/calibration split")
    counts = {m: {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "uncertain": 0}
              for m in ("summary", "visual")}
    provenance, proxy_used = [], False
    for private in cases:
        case = {key: value for key, value in private.items() if key in allowed}
        pages = _pool(case)[:5]
        labels = private.get("page_labels")
        if labels is None:
            evidence = private.get("evidence_pages")
            if not isinstance(evidence, list):
                raise ValueError("Calibration case requires page_labels or evidence_pages")
            evidence = set(valid_pages(evidence, case["n_pages"]))
            labels = {str(p): p in evidence for p in pages}
            proxy_used = True
        if not isinstance(labels, dict):
            raise ValueError("Calibration page_labels must be a mapping")
        trace = []
        for modality in ("summary", "visual"):
            visual = pages if modality == "visual" else []
            result = _ask(api, case, trace, "i7_calibration_" + modality,
                          _observation_prompt(case, pages, visual_pages=visual), visual)
            evaluated = set()
            for item in _records(_parse(result).get("observations")):
                if not isinstance(item, dict):
                    continue
                p = item.get("page")
                if type(p) is not int:
                    continue
                truth = labels.get(str(p), labels.get(p))
                if p not in pages or p in evaluated or truth not in (True, False, 0, 1):
                    continue
                evaluated.add(p)
                verdict = item.get("verdict")
                if verdict not in {"relevant", "irrelevant"}:
                    counts[modality]["uncertain"] += 1
                    continue
                predicted = verdict == "relevant"
                key = "tp" if truth and predicted else "fn" if truth else "fp" if predicted else "tn"
                counts[modality][key] += 1
        provenance.append({"sample_id": case["sample_id"], "split": case["split"],
                           "pages": pages, "request_ids": [t["request_id"] for t in trace]})
    config = copy.deepcopy(DEFAULT_CALIBRATION)
    config.update(status="fitted_calibration_proxy", calibration_cases=provenance,
                  counts=counts, annotation_proxy_used=proxy_used,
                  label_caveat="Estimated on separate labeled cases. Evidence-page annotations "
                  "may be non-exhaustive; rates are diagnostic proxies, not correctness guarantees.")
    for modality, values in counts.items():
        positive = values["tp"] + values["fn"]
        negative = values["fp"] + values["tn"]
        if positive == 0 or negative == 0:
            raise ValueError("Both positive and negative calibration observations are required")
        config[modality] = {"sensitivity": (values["tp"] + 1) / (positive + 2),
                            "false_positive_rate": (values["fp"] + 1) / (negative + 2)}
    folder = Path(workdir)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "navigation_calibration.json"
    path.write_text(_json(config) + "\n")
    return config


def run(case, api, arm, workdir):
    if arm not in ARMS:
        raise ValueError("Unknown T060 navigation arm: " + str(arm))
    if int(case["n_pages"]) < 1:
        raise ValueError("Document must contain pages")
    if arm.startswith("i6_"):
        return _memory(case, api, arm, workdir)
    if arm.startswith("i7_"):
        return _belief(case, api, arm, workdir)
    return _audit(case, api, arm, workdir)
