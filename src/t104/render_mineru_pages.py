"""Render the evidence pages of the row-cell questions for MinerU parsing.

Runs under the T061 env (PyMuPDF available). Writes 200-dpi PNGs to
/DataDisk1/yzx/doct/artifacts/mineru_pages, keyed by doc id and 1-based page.

Usage:
  /DataDisk2/yzx/doct/artifacts/T061/env/bin/python -m src.t104.render_mineru_pages
"""
import json
from pathlib import Path

import pymupdf

ROOT = Path("research/results/T104")
PDF_ROOTS = [
    Path("/DataDisk2/yzx/doct/artifacts/T093/pdfs"),
    Path("/DataDisk2/yzx/doct/artifacts/T104/pubtables_pdfs"),
]
OUT = Path("/DataDisk1/yzx/doct/artifacts/mineru_pages")
DPI = 200


def pdf_path(doc_id):
    for r in PDF_ROOTS:
        p = r / f"{doc_id}.pdf"
        if p.exists():
            return p
    return None


def main():
    questions = json.load(open(ROOT / "pubtables_cell_full.json"))
    needed = sorted({(x["doc_id"], p) for x in questions for p in x["pages"] if isinstance(p, int) and p > 0})
    print(f"pages needed: {len(needed)}", flush=True)
    skipped = []
    for doc_id, page_no in needed:
        out = OUT / doc_id / f"page_{page_no:04d}.png"
        if out.exists():
            continue
        pdf = pdf_path(doc_id)
        if pdf is None:
            skipped.append((doc_id, page_no, "missing_pdf"))
            continue
        doc = pymupdf.open(pdf)
        if page_no < 1 or page_no > len(doc):
            skipped.append((doc_id, page_no, f"out_of_range len={len(doc)}"))
            doc.close()
            continue
        pix = doc[page_no - 1].get_pixmap(dpi=DPI, colorspace=pymupdf.csRGB, alpha=False)
        out.parent.mkdir(parents=True, exist_ok=True)
        pix.save(out)
        doc.close()
        print(f"rendered {doc_id} p{page_no} {pix.width}x{pix.height}", flush=True)
    json.dump(skipped, open(ROOT / "mineru_render_skipped.json", "w"), indent=1)
    print(f"skipped {len(skipped)}: {skipped[:10]}", flush=True)


if __name__ == "__main__":
    main()