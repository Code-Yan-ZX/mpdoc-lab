"""T105 E19: content-based native-text cell reader for natural row-cell questions.

The benchmark's evidence-page indices can be offset from the PDF pagination (e.g.,
PMC10349269's "Daci" row is on PDF page 5 while the annotation points to page 7). POTATR's
cell grid also mis-binds some rows/columns. This reader bypasses both:

  1. search every PDF page for the predicted row label;
  2. search every page for the predicted column header and take its x position;
  3. on the row's line (or the next two lines for wrapped cells), pick the numeric token
     whose x center is closest to the header x.

It is a binding-preserving interface: it only looks for the roles the learned model named.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import pymupdf

sys.path.insert(0, ".")
from src.t105.e8_rowcell_binding import label_score  # noqa: E402

OUT = Path("research/results/T105")
PDF = Path("/DataDisk2/yzx/doct/artifacts/T104/pubtables_pdfs")
NUM = re.compile(r"^[\(\$]?-?\d[\d,]*(?:\.\d+)?[\)%]?$")


def num(text):
    text = str(text).replace(",", "").replace("$", "").replace("%", "").strip()
    text = text.strip("()")
    if not re.fullmatch(r"-?\d+(?:\.\d+)?", text):
        return None
    return float(text)


def lines_of(page):
    words = page.get_text("words")
    groups = defaultdict(list)
    for w in words:
        groups[(w[5], w[6])].append(w)
    lines = []
    for ws in groups.values():
        ws.sort(key=lambda w: w[0])
        text = " ".join(w[4] for w in ws)
        lines.append({
            "text": text,
            "words": ws,
            "x0": min(w[0] for w in ws),
            "x1": max(w[2] for w in ws),
            "y0": min(w[1] for w in ws),
        })
    return lines


def page_window(pages, n_pages):
    pages = [p for p in (pages or []) if isinstance(p, int)]
    if not pages:
        return set(range(1, n_pages + 1))
    lo = max(1, min(pages) - 3)
    hi = min(n_pages, max(pages) + 3)
    return set(range(lo, hi + 1))


def row_candidates(doc, label, allowed):
    out = []
    for pno, page in enumerate(doc, 1):
        if pno not in allowed:
            continue
        for line in lines_of(page):
            score = label_score(label, line["text"])
            if score >= 0.6:
                out.append((score, pno, line))
    out.sort(key=lambda x: -x[0])
    return out[:20]


def header_candidates(doc, column, allowed):
    out = []
    for pno, page in enumerate(doc, 1):
        if pno not in allowed:
            continue
        for line in lines_of(page):
            if line["y0"] > page.rect.height * 0.55:
                continue
            # A header line may contain several columns; score each word and the phrase.
            line_score = label_score(column, line["text"])
            best_word = None
            for w in line["words"]:
                score = label_score(column, w[4])
                if best_word is None or score > best_word[0]:
                    best_word = (score, (w[0] + w[2]) / 2)
            if best_word and best_word[0] >= 0.5:
                out.append((best_word[0], pno, best_word[1], line["y0"]))
            elif line_score >= 0.7:
                out.append((line_score, pno, (line["x0"] + line["x1"]) / 2, line["y0"]))
    out.sort(key=lambda x: -x[0])
    return out[:30]


def value_for(doc, label, column, pages):
    allowed = page_window(pages, len(doc))
    rows = row_candidates(doc, label, allowed)
    headers = header_candidates(doc, column, allowed)
    best = None
    for rscore, pno, line in rows:
        nums = [w for w in line["words"] if num(w[4]) is not None]
        # Wrapped cells: include the next two lines on the same page.
        if not nums:
            # Numbers in the same y-band may sit in a different PDF block/line.
            page_words = doc[pno - 1].get_text("words")
            nums = [w for w in page_words
                    if num(w[4]) is not None and abs(w[1] - line["y0"]) < 6]
        if not nums:
            page_lines = lines_of(doc[pno - 1])
            after = [l for l in page_lines if l["y0"] > line["y0"]][:2]
            nums = [w for l in after for w in l["words"] if num(w[4]) is not None]
        for hscore, hpno, hx, hy in headers:
            if hpno == pno and hy > line["y0"]:
                continue  # a header must be above the row on the same page
            page_pen = 0.0 if hpno == pno else 0.6
            for w in nums:
                xc = (w[0] + w[2]) / 2
                dist = abs(xc - hx)
                score = rscore + hscore - page_pen - min(dist / 250.0, 0.5)
                if best is None or score > best[0]:
                    best = (score, num(w[4]), pno, round(dist, 1))
    return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    predictions = json.load(open("research/results/T104/synth_rowcell_transfer.json"))
    page_map = {r["qid"]: r.get("pages") or []
                for r in json.load(open("research/results/T104/pubtables_cell_full.json"))}
    if args.limit:
        predictions = predictions[: args.limit]
    rows = []
    for item in predictions:
        doc_id = item.get("doc_id") or item["qid"].split("__")[0]
        path = PDF / (doc_id + ".pdf")
        pred = item.get("pred") or {}
        if not path.exists() or not pred:
            rows.append({"qid": item["qid"], "gold": item.get("gold"), "pred": pred,
                         "value": None})
            continue
        doc = pymupdf.open(path)
        pages = page_map.get(item["qid"], [])
        va = value_for(doc, pred.get("row_a", ""), pred.get("column", ""), pages)
        vb = value_for(doc, pred.get("row_b", ""), pred.get("column", ""), pages)
        doc.close()
        value = None
        detail = {}
        if va and vb:
            op = pred.get("op") or "diff"
            value = (va[1] / vb[1] if op == "ratio" and vb[1] else va[1] - vb[1])
            detail = {"va": va[1], "vb": vb[1], "page_a": va[2], "page_b": vb[2],
                      "dist_a": va[3], "dist_b": vb[3]}
        rows.append({"qid": item["qid"], "gold": item.get("gold"), "pred": pred,
                     "value": value, **detail})

    def correct(value, gold):
        try:
            return value is not None and abs(float(value) - float(
                str(gold).replace(",", ""))) <= max(1e-6, 1e-4 * abs(float(gold)))
        except Exception:
            return False

    summary = {
        "n": len(rows),
        "answered": sum(1 for r in rows if r["value"] is not None),
        "correct": sum(1 for r in rows if correct(r["value"], r["gold"])),
    }
    summary["accuracy"] = round(summary["correct"] / summary["n"], 4) if summary["n"] else None
    summary["precision"] = (round(summary["correct"] / summary["answered"], 4)
                            if summary["answered"] else None)
    (OUT / "e19_native_cell.json").write_text(json.dumps(rows, indent=1))
    (OUT / "e19_native_cell_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    for r in rows:
        if correct(r["value"], r["gold"]):
            print("OK", r["qid"], r["value"], r["gold"], r.get("page_a"), r.get("page_b"))


if __name__ == "__main__":
    main()