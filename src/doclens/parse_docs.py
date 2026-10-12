"""T009 - DocLens reproduction: document parsing with MinerU (the paper's tool).

Runs the MinerU CLI over each MMLongBench-Doc PDF (OCR + layout detection) and
normalises the output into one JSON per document:

  $ARTIFACT_ROOT/doclens/parse/{doc_stem}.json
    {"doc_id": "...", "n_pages": N,
     "pages": {"1": {"text": "<markdown OCR text>",
                     "blocks": [{"cat": "figure"|"table",
                                 "bbox_norm": [x0,y0,x1,y1],
                                 "est_pixels": int}]}, ...}}

Bboxes come from MinerU's middle.json layout_dets (categories figure=3, table=5)
normalised by the page size; crops are taken at runtime from the dpi=144 page
PNGs (identical images to our SimpleDoc+ runs), per Eq. 8 of the paper.

Resumable: docs with an existing parse JSON are skipped.
Parallelism: one MinerU process per GPU, documents queued per shard.
"""
import os
import sys
import json
import glob
import argparse
import subprocess

REPO = "/home/yzx/doct/mpdoc-lab"
DOC_DIR = f"{REPO}/data/MMLongBench/documents"
PARSE_DIR = "/home/yzx/doct/artifacts/doclens/parse"
RAW_DIR = "/home/yzx/doct/artifacts/doclens/raw"
MINERU = "/home/yzx/doct/artifacts/envs/mineru/bin/mineru"  # pinned 2.5.4 (classic local CLI; 4.x is a cloud-library rework)

FIG_CATS = {3, 8}   # figure, inline-figure
TAB_CATS = {5, 9}   # table, inline-table


def doc_stem(doc_id):
    return doc_id[:-4] if doc_id.endswith(".pdf") else doc_id


def run_mineru(pdf, device):
    env = dict(os.environ, MINERU_MODEL_SOURCE="modelscope",
               CUDA_VISIBLE_DEVICES=device)
    r = subprocess.run([MINERU, "-p", pdf, "-o", RAW_DIR, "-d", "cuda"],
                       env=env, capture_output=True, text=True, timeout=3600)
    if r.returncode != 0:
        raise RuntimeError(f"mineru failed for {pdf}: {r.stderr[-1500:]}")


def find_output(pdf_stem):
    cands = glob.glob(f"{RAW_DIR}/**/{pdf_stem}/**/*middle*.json", recursive=True)
    return cands[0] if cands else None


def normalize(pdf_path, pdf_stem):
    middle_path = find_output(pdf_stem)
    if middle_path is None:
        raise RuntimeError(f"no mineru output found for {pdf_stem}")
    middle = json.load(open(middle_path, encoding="utf-8"))
    # content_list sits next to middle.json in mineru outputs
    cl_path = middle_path.replace("middle", "content_list")
    content = json.load(open(cl_path, encoding="utf-8")) if os.path.exists(cl_path) else []

    pages_text = {}
    for item in content:
        p = item.get("page_idx")
        if p is None:
            continue
        bucket = pages_text.setdefault(p, [])
        if item.get("type") == "text":
            bucket.append(item.get("text", ""))
        elif item.get("type") == "table":
            body = item.get("table_body", "")
            cap = item.get("table_caption") or item.get("table_footnote") or ""
            bucket.append((cap + "\n" + body).strip())
        elif item.get("type") == "image":
            cap = " ".join(item.get("img_caption") or [])
            bucket.append(cap.strip())

    out = {"doc_id": os.path.basename(pdf_path), "n_pages": len(middle["pdf_info"]),
           "pages": {}}
    for page in middle["pdf_info"]:
        p = page["page_idx"]
        pw, ph = page.get("page_size", [1, 1])
        blocks = []
        for det in page.get("layout_dets", []):
            cat = det.get("category_id")
            if cat not in FIG_CATS | TAB_CATS:
                continue
            x0, y0, x1, y1 = det["bbox"]
            nx0, ny0, nx1, ny1 = x0 / pw, y0 / ph, x1 / pw, y1 / ph
            area = max(0.0, nx1 - nx0) * max(0.0, ny1 - ny0)
            if area < 0.01:  # skip slivers / rules
                continue
            blocks.append({"cat": "table" if cat in TAB_CATS else "figure",
                           "bbox_norm": [round(v, 4) for v in (nx0, ny0, nx1, ny1)],
                           "est_pixels": int(area * 1190 * 1540)})  # dpi=144 page size
        txt = "\n\n".join(t for t in pages_text.get(p, []) if t).strip()
        out["pages"][str(p + 1)] = {"text": txt, "blocks": blocks}  # 1-indexed pages
    os.makedirs(PARSE_DIR, exist_ok=True)
    dst = f"{PARSE_DIR}/{pdf_stem}.json"
    tmp = dst + ".tmp"
    json.dump(out, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
    os.replace(tmp, dst)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n_shards", type=int, default=1)
    ap.add_argument("--device", default="0")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    pdfs = sorted(glob.glob(f"{DOC_DIR}/*.pdf"))[args.shard::args.n_shards]
    if args.limit:
        pdfs = pdfs[:args.limit]
    for pdf in pdfs:
        stem = doc_stem(os.path.basename(pdf))
        if os.path.exists(f"{PARSE_DIR}/{stem}.json"):
            print(f"[parse] skip {stem}", flush=True)
            continue
        try:
            run_mineru(pdf, args.device)
            dst = normalize(pdf, stem)
            print(f"[parse] OK {stem} -> {dst}", flush=True)
        except Exception as e:
            print(f"[parse] FAIL {stem}: {e}", flush=True)


if __name__ == "__main__":
    main()
