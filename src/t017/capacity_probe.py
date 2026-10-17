"""Probe one real 13-original-page request without asking a benchmark question.

Selection uses only the frozen 240-row cohort's actual legacy page lists and PDF
geometry. ``--dry-run`` checks the selection on CPU, without model calls or any
output-file mutation. Run only against an already managed Qwen endpoint.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

ART = Path("/home/yzx/doct/artifacts")
COHORT = ROOT / "research/results/T017/cohort.jsonl"
DOCUMENTS = ROOT / "data/MMLongBench/documents"
DEFAULT_OUTPUT = ROOT / "research/results/T017/capacity_probe.json"
DPI = 150


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def select_probe(cohort_path: Path = COHORT) -> dict[str, Any]:
    """Pick the largest eligible 13-image geometry without observing answers."""
    import fitz

    cohort = [json.loads(line) for line in cohort_path.read_text().splitlines() if line.strip()]
    if len(cohort) != 240 or len({row["sample_id"] for row in cohort}) != 240:
        raise ValueError("Capacity probe requires the complete frozen 240-row cohort")
    metadata: dict[str, list[dict[str, Any]]] = {}
    candidates = []
    for row in cohort:
        initial = row["initial_pages"]
        if len(initial) != 9 or row["page_count"] < 13:
            continue
        doc_id = row["input"]["doc_id"]
        if doc_id not in metadata:
            with fitz.open(DOCUMENTS / doc_id) as pdf:
                if pdf.page_count != row["page_count"]:
                    raise ValueError(f"Frozen PDF page count changed: {doc_id}")
                metadata[doc_id] = []
                for index in range(pdf.page_count):
                    rectangle = pdf.load_page(index).rect
                    # PyMuPDF rounds transformed rectangle corners, so retain
                    # physical geometry and use its actual pixel bounds here.
                    bounds = (rectangle * fitz.Matrix(DPI / 72, DPI / 72)).irect
                    metadata[doc_id].append({"page": index + 1, "pdf_width_points": rectangle.width,
                        "pdf_height_points": rectangle.height, "render_width": bounds.width,
                        "render_height": bounds.height, "render_pixels": bounds.width * bounds.height})
        sizes = {item["page"]: item for item in metadata[doc_id]}
        if len(set(initial)) != 9 or any(page not in sizes for page in initial):
            raise ValueError("Frozen initial legacy pages are invalid")
        top30 = set(row["candidate_pages"][:30])
        remaining = sorted((page for page in sizes if page not in initial),
                           key=lambda page: (-sizes[page]["render_pixels"], page))
        extra: list[int] = []
        # An actual legacy page may already lie outside the candidate top30.
        if not (set(initial) - top30):
            outside = [page for page in remaining if page not in top30]
            if outside:
                extra.append(outside[0])
        extra.extend(page for page in remaining if page not in extra)
        selected = sorted(initial + extra[:4])
        if len(selected) != 13:
            raise ValueError("Cannot construct 13 unique original PDF pages")
        candidates.append({"sample_id": row["sample_id"], "doc_id": doc_id,
            "page_count": row["page_count"], "initial_pages": initial, "probe_pages": selected,
            "additional_pages": sorted(set(selected) - set(initial)),
            "legacy_top30": row["candidate_pages"][:30],
            "top30_outside_pages": sorted(set(selected) - top30),
            "outside_top30_available": bool(set(sizes) - top30),
            "total_render_pixels": sum(sizes[page]["render_pixels"] for page in selected),
            "page_geometry": [sizes[page] for page in selected]})
    if not candidates:
        raise ValueError("No frozen sample has actual legacy 9 pages and a PDF with at least 13 pages")
    # Geometry is a workload choice, not an accuracy-based sample filter.
    candidates.sort(key=lambda item: (not item["outside_top30_available"], -item["total_render_pixels"],
                                      item["doc_id"], item["sample_id"]))
    selected = candidates[0]
    if selected["outside_top30_available"] and not selected["top30_outside_pages"]:
        raise ValueError("Outside-top30 coverage was not exercised")
    return {"selection": selected, "eligible_cohort_rows": len(candidates),
        "outside_top30_eligible_rows": sum(item["outside_top30_available"] for item in candidates),
        "selection_rule": "prefer actual legacy9 rows allowing outside-top30 coverage, then max total 150dpi pixel area; preserve legacy pages, add four large valid pages, force outside-top30 when available; stable doc/sample ties",
        "cohort_sha256": sha256(cohort_path), "cohort_size": len(cohort)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8040/v1")
    parser.add_argument("--model", default="docmemo-model")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--dry-run", action="store_true", help="CPU geometry selection only; no API call or output mutation")
    args = parser.parse_args()
    plan = select_probe()
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False))
        return
    if args.output.exists():
        raise FileExistsError("Preserve the previous capacity probe; select a new --output path")

    import httpx
    from openai import OpenAI
    from src.t015.run_t015 import call_model, images_for_pages
    from src.t017.engine import parse_object

    selection = plan["selection"]
    doc_id = selection["doc_id"]
    ordered, images, hashes = images_for_pages(doc_id, selection["probe_pages"], DOCUMENTS, ART / "pagecache/dpi150")
    if ordered != selection["probe_pages"] or len(images) != 13 or [row["page"] for row in hashes] != ordered:
        raise ValueError("The rendered 13-page request does not match selected PDF page IDs")
    prompt = (
        "This is an image-input capacity and label-order check, not a document question. "
        "Each image has an attached PDF PAGE label. Read these attached labels; do not use "
        "printed page numbers inside the document. Return exactly one JSON object with "
        "first_pdf_page (integer label of the first image), last_pdf_page (integer label of the last image), "
        "and image_count (number of attached images). Do not discuss the document contents."
    )
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for page, encoded in zip(ordered, images):
        content.extend([{"type": "text", "text": f"PDF PAGE {page} (physical PDF page ID):"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded, "detail": "high"}}])
    expected = {"first_pdf_page": ordered[0], "last_pdf_page": ordered[-1], "image_count": 13}
    output = {"status": "prepared", "benchmark_question_or_answer_in_prompt": False, **plan,
        "pdf_sha256": sha256(DOCUMENTS / doc_id), "expected_labels": expected,
        "image_mapping": hashes, "prompt": prompt,
        "config": {"base_url": args.base_url, "model": args.model, "max_tokens": 100,
            "dpi": DPI, "temperature": 0.1, "top_p": 0.001, "repetition_penalty": 1.05,
            "thinking": False, "sdk_max_retries": 0, "cache_enabled": False,
            "source_sha256": {str(path.relative_to(ROOT)): sha256(path) for path in
                (Path(__file__), ROOT / "src/t015/run_t015.py", ROOT / "src/t017/engine.py", COHORT)}}}
    save(args.output, output)
    started = time.time()
    try:
        with OpenAI(api_key="EMPTY", base_url=args.base_url, timeout=1200, max_retries=0,
                    http_client=httpx.Client(trust_env=False)) as client:
            raw, record = call_model(client, args.model, content, "capacity_probe", 100, ordered, hashes)
        parsed, notes = parse_object(raw, marker="first_pdf_page")
        label_check = (parsed is not None and all(type(parsed.get(key)) is int and parsed[key] == value
                                                for key, value in expected.items()))
        output.update(status="completed", call=record, raw=raw, parsed=parsed, parser_notes=notes,
            label_check_passed=label_check,
            capacity_passed=record.get("usage") is not None and record.get("finish_reason") == "stop",
            elapsed_seconds=round(time.time() - started, 3), error=None)
    except Exception as exc:
        output.update(status="failed", capacity_passed=False, label_check_passed=False,
            elapsed_seconds=round(time.time() - started, 3), error=f"{type(exc).__name__}: {exc}")
        save(args.output, output)
        raise
    save(args.output, output)
    print(json.dumps({key: output[key] for key in
        ("status", "capacity_passed", "label_check_passed", "elapsed_seconds", "expected_labels")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
