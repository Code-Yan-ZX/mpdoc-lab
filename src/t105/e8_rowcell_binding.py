"""T105 E8: natural row-cell binding certificate and targeted acquisition.

Re-parses the 46 PubTables-QA row-cell questions with POTATR (CPU), caches the grid, then
tests a binding certificate:

  * candidate columns = parsed headers matching the question's column name, resolved
    per page (a missing header may be borrowed from the previous page by column index);
  * candidate rows    = parsed row labels matching the two named rows, using the leftmost
    columns first and then any cell in the row as acquired evidence;
  * values            = cells at the candidate (row, page-specific column).

The existing T104 per-question output (`pubtables_cell_full.json`) is the baseline
(7/46 correct, 15 answered).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import pymupdf

sys.path.insert(0, ".")
sys.path.insert(0, "/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/src")
sys.path.insert(0, "/DataDisk2/yzx/doct/artifacts/T090/potatr/deps")

ROOT = Path("research/results/T105")
CACHE = ROOT / "rowcell_grids"
PDF_ROOTS = [Path("/DataDisk2/yzx/doct/artifacts/T093/pdfs"),
             Path("/DataDisk2/yzx/doct/artifacts/T104/pubtables_pdfs")]
CONFIG = "/DataDisk2/yzx/doct/artifacts/T090/potatr/vendor/configs/model/potatr_v1.json"
WEIGHTS = "/DataDisk2/yzx/doct/artifacts/T090/potatr/POTATR-v1.1-Pub.safetensors"
STOP = set("the a an of in on for to and or is are was were what which how many much "
           "according table column row value values total all".split())


def pdf_path(doc_id):
    for root in PDF_ROOTS:
        path = root / (doc_id + ".pdf")
        if path.exists():
            return path
    return None


def toks(text):
    return {w for w in re.findall(r"[a-z0-9]+", str(text).lower())
            if len(w) > 1 and w not in STOP}


def overlap(target, text):
    tt, nt = toks(target), toks(text)
    if not tt or not nt:
        return 0.0
    return len(tt & nt) / max(1, len(tt))


def label_score(label, text):
    """Fraction of the label's tokens present in text, with substring as a shortcut."""
    n = str(label).lower().strip()
    t = str(text).lower()
    if n and (n in t or t in n):
        return 1.0
    lt, tt = toks(label), toks(text)
    if not lt:
        return 0.0
    return len(lt & tt) / len(lt)


def num(text):
    text = str(text).replace(",", "").replace("$", "").replace("%", "").strip()
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", text):
        return None
    return float(text)


def _install_pylcs_shim():
    """POTATR's metrics module imports a cp310 pylcs extension; the LCS function is not
    used by inference. Shim it so the parser can run in the T061 Python 3.12 env."""
    import types
    if "pylcs" not in sys.modules:
        shim = types.ModuleType("pylcs")
        shim.lcs_sequence_length = lambda a, b: 0
        sys.modules["pylcs"] = shim


def parse_one(model, margs, question):
    path = pdf_path(question["doc_id"])
    if path is None:
        return None
    pages = [p for p in (question.get("pages") or []) if isinstance(p, int)]
    doc = pymupdf.open(path)
    per_page = {}
    from PIL import Image
    from potatr import inference
    for page_no in pages:
        if page_no < 1 or page_no > len(doc):
            continue
        page = doc[page_no - 1]
        words = page.get_text("words")
        pixels = page.get_pixmap(dpi=100, colorspace=pymupdf.csRGB, alpha=False)
        img = Image.frombytes("RGB", (pixels.width, pixels.height), pixels.samples)
        scale = 100 / 72
        to_img = page.rotation_matrix * pymupdf.Matrix(scale, scale)
        tokens = [{"bbox": list(pymupdf.Rect(w[:4]) * to_img), "text": w[4],
                   "block_num": w[5], "line_num": w[6], "span_num": w[7]} for w in words]
        parsed, _ = inference.run_on_page(model, margs, img, tokens)
        headers, rows = {}, {}
        for table in parsed:
            for cell in table["cells"]:
                text = (cell.get("cell_text") or "").strip()
                cols = cell.get("column_nums") or []
                row_ids = cell.get("row_nums") or []
                if not text or not cols:
                    continue
                if cell.get("header"):
                    for ci in cols:
                        headers.setdefault(ci, []).append(text)
                else:
                    for ri in row_ids:
                        rows.setdefault(ri, []).append({"cols": cols, "text": text})
        per_page[str(page_no)] = {"headers": headers, "rows": rows}
    doc.close()
    return per_page


def build_binding(per_page):
    """Per-page headers, left-column row labels, all-cell row text, and values."""
    headers = {int(p): {int(ci): list(labels)
                        for ci, labels in data["headers"].items()}
               for p, data in per_page.items()}
    row_texts, row_all_text, row_vals = {}, {}, {}
    for page_str, data in per_page.items():
        page = int(page_str)
        for ri, cells in data["rows"].items():
            cols = sorted({ci for cell in cells for ci in cell["cols"]})
            left = " ".join(cell["text"] for cell in cells
                            if cell["cols"] and min(cell["cols"]) == cols[0]).strip()
            key = (page, int(ri))
            if left:
                row_texts[key] = left
            row_all_text[key] = " ".join(cell["text"] for cell in cells)
            for cell in cells:
                for ci in cell["cols"]:
                    value = num(cell["text"])
                    if value is not None:
                        row_vals.setdefault(key, {}).setdefault(int(ci), []).append(value)
    return headers, row_texts, row_all_text, row_vals


def best_column(headers, page, name, borrowed=False):
    """Best matching column on a page; optionally borrow the previous page's index."""
    candidates = []
    for p in ([page] if not borrowed else [page, page - 1]):
        for ci, labels in headers.get(p, {}).items():
            score = max((label_score(lab, name) for lab in labels), default=0.0)
            if score >= 0.5:
                candidates.append((score, p, ci))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    score, source_page, ci = candidates[0]
    # If borrowed from page-1, keep its column index on the current page.
    return {"ci": ci, "score": score, "source_page": source_page, "page": page}


def row_candidates(row_texts, target, threshold=0.5):
    scored = [(key, overlap(target, text)) for key, text in row_texts.items()]
    scored = [(key, s) for key, s in scored if s >= threshold]
    scored.sort(key=lambda x: -x[1])
    return scored


def question_row_candidates(row_texts, question, threshold=0.6):
    scored = [(key, label_score(text, question)) for key, text in row_texts.items()]
    scored = [(key, s) for key, s in scored if s >= threshold and toks(row_texts[key])]
    scored.sort(key=lambda x: -x[1])
    return scored


def resolve(question, per_page):
    headers, row_texts, row_all_text, row_vals = build_binding(per_page)
    schema = question.get("schema") or {}
    column_name = schema.get("column_name") or ""
    # The plan's row ids are indices into the T104 row_texts insertion order.
    row_ids = {i: key for i, key in enumerate(row_texts)}
    try:
        ra_key = row_ids.get(int(schema.get("row_a")))
        rb_key = row_ids.get(int(schema.get("row_b")))
    except Exception:
        ra_key = rb_key = None
    stage = {"qid": question["qid"], "doc_id": question["doc_id"],
             "answer": question["answer"], "column_name": column_name,
             "plan_row_a": [list(ra_key), row_texts.get(ra_key, "")] if ra_key else None,
             "plan_row_b": [list(rb_key), row_texts.get(rb_key, "")] if rb_key else None}
    if ra_key is None or rb_key is None:
        stage["result"] = "no_plan_rows"
        return stage

    plan_keys = {k for k in (ra_key, rb_key) if k is not None}

    def rscore(key, base):
        return 2.0 if key in plan_keys else base

    def evaluate(rows_a, rows_b, use_borrow, label):
        out = {"stage": label, "answers": [], "row_a_candidates": len(rows_a),
               "row_b_candidates": len(rows_b)}
        for key_a, score_a in rows_a[:12]:
            for key_b, score_b in rows_b[:12]:
                if key_a == key_b:
                    continue
                ca = best_column(headers, key_a[0], column_name, borrowed=use_borrow)
                cb = best_column(headers, key_b[0], column_name, borrowed=use_borrow)
                if ca is None or cb is None:
                    continue
                va = (row_vals.get(key_a) or {}).get(ca["ci"])
                vb = (row_vals.get(key_b) or {}).get(cb["ci"])
                if not va or not vb:
                    continue
                op = schema.get("op") or "diff"
                value = (va[0] / vb[0] if op == "ratio" and vb[0] else va[0] - vb[0])
                out["answers"].append({"column_a": ca["ci"], "column_b": cb["ci"],
                                       "row_a": list(key_a), "row_b": list(key_b),
                                       "value": value,
                                       "score": round(rscore(key_a, score_a)
                                                      + rscore(key_b, score_b)
                                                      + ca["score"] + cb["score"], 4)})
        out["n_answers"] = len(out["answers"])
        out["unique"] = len({round(a["value"], 9) for a in out["answers"]})
        out["top1"] = None
        if out["answers"]:
            best = max(a["score"] for a in out["answers"])
            top = [a for a in out["answers"] if a["score"] == best]
            if len({round(a["value"], 9) for a in top}) == 1:
                out["top1"] = top[0]
        return out

    # Question-driven binding: rows whose first-column label is named in the question.
    qrows = question_row_candidates(row_texts, question["question"])
    if schema.get("op") in (None, "diff", "ratio") and len(qrows) >= 2:
        ra, rb = qrows, qrows
    else:
        ra = row_candidates(row_texts, row_texts.get(ra_key, ""))
        rb = row_candidates(row_texts, row_texts.get(rb_key, ""))
    # Always include the plan's rows as candidates, with a strong prior.
    if ra_key is not None and ra_key not in dict(ra):
        ra = [(ra_key, 2.0)] + ra
    if rb_key is not None and rb_key not in dict(rb):
        rb = [(rb_key, 2.0)] + rb
    stage["question_rows"] = [[list(k), round(v, 3)] for k, v in qrows[:10]]
    first = evaluate(ra, rb, False, "certificate")
    stage["certificate"] = first

    if first["n_answers"] == 0 or first["unique"] > 1:
        # Acquire row labels from any cell in the row, and borrow headers from page-1.
        extra_a = [(key, label_score(text, question["question"]))
                   for key, text in row_all_text.items()
                   if label_score(text, question["question"]) >= 0.6]
        extra_b = extra_a
        merged_a = dict(ra)
        merged_b = dict(rb)
        for key, score in extra_a:
            merged_a[key] = max(merged_a.get(key, 0), score)
        for key, score in extra_b:
            merged_b[key] = max(merged_b.get(key, 0), score)
        second = evaluate(sorted(merged_a.items(), key=lambda x: -x[1]),
                          sorted(merged_b.items(), key=lambda x: -x[1]),
                          True, "acquired")
        stage["acquired"] = second
        stage["acquired_rows_added"] = len(merged_a) + len(merged_b) - len(ra) - len(rb)
    else:
        stage["acquired"] = None
    return stage


def summarize(rows):
    def correct(value, gold):
        try:
            return abs(float(value) - float(str(gold).replace(",", ""))) <= max(
                1e-6, 1e-4 * abs(float(gold)))
        except Exception:
            return False

    out = {"n": len(rows)}
    for stage in ("certificate", "acquired"):
        answered = [r for r in rows if r.get(stage) and r[stage]["n_answers"]]
        ok = [r for r in answered if any(correct(a["value"], r["answer"])
                                         for a in r[stage]["answers"])]
        out[stage] = {"answered": len(answered), "correct": len(ok),
                      "precision": round(len(ok) / len(answered), 4) if answered else None}
    for stage in ("certificate", "acquired"):
        sub = [r for r in rows if r.get(stage) and r[stage].get("top1")]
        ok = [r for r in sub if correct(r[stage]["top1"]["value"], r["answer"])]
        out[stage + "_top1"] = {"answered": len(sub), "correct": len(ok),
                                "precision": round(len(ok) / len(sub), 4) if sub else None}
    out["certificate_unique_correct"] = sum(
        1 for r in rows if r.get("certificate") and r["certificate"]["unique"] == 1
        and any(correct(a["value"], r["answer"]) for a in r["certificate"]["answers"]))
    out["acquired_unique_correct"] = sum(
        1 for r in rows if r.get("acquired") and r["acquired"]["unique"] == 1
        and any(correct(a["value"], r["answer"]) for a in r["acquired"]["answers"]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--parse", action="store_true")
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    questions = json.load(open("research/results/T104/pubtables_cell_full.json"))
    if args.limit:
        questions = questions[: args.limit]
    if args.parse:
        _install_pylcs_shim()
        from potatr import inference
        model, margs = inference.load_model([CONFIG], WEIGHTS, "cpu")
        started = time.time()
        for i, q in enumerate(questions):
            path = CACHE / (q["qid"] + ".json")
            if path.exists():
                continue
            parsed = parse_one(model, margs, q)
            if parsed is not None:
                path.write_text(json.dumps(parsed))
            print(f"{i+1}/{len(questions)} {q['qid']} {time.time()-started:.1f}s", flush=True)
    rows = []
    for q in questions:
        path = CACHE / (q["qid"] + ".json")
        if not path.exists():
            continue
        rows.append(resolve(q, json.loads(path.read_text())))
    (ROOT / "e8_rowcell_binding.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(summarize(rows), indent=2))


if __name__ == "__main__":
    main()