"""Build a cached per-page text index for MMLongBench-Doc (PyMuPDF)."""
import json, os, sys
from pathlib import Path
import fitz

DOC_DIR = Path("/home/yzx/doct/artifacts/data/MMLongBench/documents")
OUT = Path("research/results/T104/page_text.jsonl")


def build():
    rows = []
    for pdf in sorted(DOC_DIR.glob("*.pdf")):
        doc = fitz.open(pdf)
        for i, page in enumerate(doc, start=1):
            rows.append({
                "doc_id": pdf.name,
                "page": i,
                "n_pages": len(doc),
                "text": page.get_text("text"),
                "width": round(page.rect.width, 1),
                "height": round(page.rect.height, 1),
            })
        doc.close()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("wrote", len(rows), "pages to", OUT)


if __name__ == "__main__":
    build()
