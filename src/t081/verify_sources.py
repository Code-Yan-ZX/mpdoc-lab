"""Check T081 pair candidates against their original PDFs and observed table regions."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import repeat
import json
from pathlib import Path
import re
import unicodedata
import xml.etree.ElementTree as ET

import pymupdf

from src.t080.cohort import pdf_identity
from src.t081.pair_candidates import ART, ROOT, T079_CACHE, digest


RESULTS = ROOT / "research/results/T081"
STUDY = ART / "T081"
JOURNAL_IDS = ("nlm-id", "nlm-ta", "pmc-domain", "publisher-id")
CAPTION = re.compile(r"^\s*(?:suppl(?:ementary)?[. ]+)?table\s*[A-Z]?\d+\b", re.I)
WORD = re.compile(r"[\w]+", re.UNICODE)


def terms(value):
    return WORD.findall(unicodedata.normalize("NFKC", value).casefold())


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_text(path, value):
    destination = path.with_suffix(path.suffix + ".tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(value)
    destination.replace(path)


def history():
    index = T079_CACHE.parent / "historical_pdf_index.jsonl"
    old = read_jsonl(index)
    hashes = {r["sha256"] for r in old}
    first_pages = {r["firstpage_sha256"] for r in old if r.get("firstpage_sha256")}
    cohorts = [RESULTS.parent / run / "cohort.jsonl" for run in ("T079", "T080")]
    for r in (r for path in cohorts for r in read_jsonl(path)):
        hashes.add(r["pdf_sha256"])
        if r.get("first_page_sha256"):
            first_pages.add(r["first_page_sha256"])
    cache_paths = [T079_CACHE / "pdfs", ART / "T080/source_pdfs", ART / "T080/source_pdfs_categorical"]
    cache = [path for folder in cache_paths for path in sorted(folder.glob("PMC*.pdf"))]
    with ProcessPoolExecutor(max_workers=16) as pool:
        for pdf_hash, first in pool.map(pdf_identity, cache, chunksize=2):
            hashes.add(pdf_hash)
            if first:
                first_pages.add(first)
    return hashes, first_pages, {"history_index_rows": len(old), "cached_pdf_paths": len(cache),
                                 "unique_byte_hashes": len(hashes), "unique_first_page_hashes": len(first_pages)}


def journal_for(xml_path):
    if not xml_path.is_file():
        return None
    root = ET.parse(xml_path).getroot()
    meta = root.find("./front/journal-meta")
    if meta is None:
        return None
    ids = {el.get("journal-id-type"): (el.text or "").strip() for el in meta.findall("journal-id")}
    issns = sorted({(el.text or "").strip() for el in meta.findall("issn") if el.text})
    title = meta.findtext("journal-title-group/journal-title")
    key = next((f"{key}:{ids[key].casefold()}" for key in JOURNAL_IDS if ids.get(key)), None)
    if not key and issns:
        key = f"issn:{issns[0]}"
    if not key and title:
        key = f"title:{' '.join(terms(title))}"
    return {"key": key, "name": title, "journal_ids": ids, "issns": issns,
            "source_path": str(xml_path), "source_sha256": digest(xml_path)}


def observed_slot(page, slot, logical_table):
    box = pymupdf.Rect(slot["bbox"])
    native_extent = page.rect * page.derotation_matrix
    overlap = (box & native_extent).get_area() / box.get_area()
    if overlap < 0.96:
        raise ValueError(f"{slot['id']} box outside physical page ({overlap:.3f})")
    box_words = page.get_text("words", clip=box + (-2, -2, 2, 2))
    observed_cells = terms(" ".join(word[4] for word in box_words))
    expected = set(terms(" ".join(value for row in logical_table["grid_con"] for value in row)))
    matches = sum(word in expected for word in observed_cells)
    if len(observed_cells) < 2 or matches < max(2, len(observed_cells) * 0.25):
        raise ValueError(f"{slot['id']} has insufficient annotated/native cell correspondence ({matches}/{len(observed_cells)})")
    display = (box * page.rotation_matrix) & page.rect
    neighborhood = pymupdf.Rect(box.x0, max(0, box.y0 - 53), box.x1, box.y0 + 12) & native_extent
    captions = [line.strip() for line in page.get_textbox(neighborhood).splitlines() if CAPTION.match(line)]
    native = {
        "token_count": len(observed_cells), "source_cell_token_matches": matches,
        "box_page_coverage": round(overlap, 4),
        "page_width": page.rect.width, "page_height": page.rect.height, "page_rotation": page.rotation,
        "fractional_bbox": [display.x0 / page.rect.width, display.y0 / page.rect.height,
                            display.x1 / page.rect.width, display.y1 / page.rect.height],
        "visible_caption_candidates": captions,
        "visible_top_lines": [line.strip() for line in page.get_textbox(box).splitlines() if line.strip()][:7],
    }
    return native


def verify(row, folder):
    pmcid = row["id"]
    path = folder / f"{pmcid}.pdf"
    try:
        pdf_hash, first_page = pdf_identity(path)
        raw_source = row["sources"]["logical_table_parts"]
        source_path = Path(raw_source["path"])
        if digest(source_path) != raw_source["sha256"]:
            raise ValueError("logical source annotation changed")
        pair_source = row["sources"]["official_page_pair_labels"]
        if digest(Path(pair_source["path"])) != pair_source["sha256"]:
            raise ValueError("page-pair source annotation changed")
        raw = json.loads(source_path.read_text())
        slots = {}
        with pymupdf.open(path) as pdf:
            for kind in ("positive", "hard_terminal_negative"):
                window = row[kind]
                for key in ("anchor", "candidate", "alternate_wrong_slot"):
                    slot = window.get(key)
                    if slot is None:
                        continue
                    if slot["id"] not in slots:
                        slots[slot["id"]] = observed_slot(pdf[slot["page"] - 1], slot, raw[slot["logical_table_index"]])
                    slot["fractional_bbox"] = slots[slot["id"]]["fractional_bbox"]
            page_count = len(pdf)
        journal = journal_for(folder / f"{pmcid}.xml")
        return dict(row, pdf=str(path), pdf_sha256=pdf_hash, first_page_sha256=first_page,
                    source_url=(folder / f"{pmcid}.source-url").read_text().strip(),
                    original_pdf_verified=True, record_type="verified_source_pair",
                    pdf_page_count=page_count, journal_id=journal["key"] if journal else None, journal=journal,
                    source_verification={"visible_slots": slots,
                        "label_only_fields": ["official_label", "gold_target_slot_id", "logical_table_index",
                                              "headers", "columns", "alternate_wrong_slot", "hard_terminal_negative"],
                        "method": "original PDF slot geometry and extracted in-box text checked against logical table cells"}), None
    except (OSError, ValueError, IndexError, ET.ParseError, RuntimeError) as exc:
        return None, {"id": pmcid, "reason": str(exc)}


def run(candidates, pdfs, output, receipt):
    records, failed = [], []
    manifest = read_jsonl(candidates)
    with ProcessPoolExecutor(max_workers=12) as pool:
        for row, error in pool.map(verify, manifest, repeat(pdfs)):
            if error:
                failed.append(error)
            else:
                records.append(row)
    print(f"Original PDF geometry checked for {len(records)}/{len(manifest)} articles", flush=True)
    byte_hashes, first_pages, seen_counts = history()
    verified = []
    for row in records:
        if row["pdf_sha256"] in byte_hashes or row["first_page_sha256"] in first_pages:
            failed.append({"id": row["id"], "reason": "overlap with prior or another current physical PDF"})
            continue
        verified.append(row)
        byte_hashes.add(row["pdf_sha256"])
        if row["first_page_sha256"]:
            first_pages.add(row["first_page_sha256"])
    write_text(output, "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in verified))
    groups = {split: {r["journal_id"] for r in verified if r["split"] == split and r["journal_id"]}
              for split in ("development", "holdout")}
    result = {"source_candidate_manifest_sha256": digest(candidates), "verified_manifest_sha256": digest(output),
              "seen_before": seen_counts, "verified_count": len(verified), "failures": failed,
              "splits": Counter(r["split"] for r in verified), "journal_groups": {s: len(g) for s, g in groups.items()},
              "journals_missing": sum(r["journal_id"] is None for r in verified),
              "cross_split_journal_groups": sorted(groups["development"] & groups["holdout"])}
    write_text(receipt, json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=RESULTS / "pair_candidates.jsonl")
    parser.add_argument("--pdfs", type=Path, default=STUDY / "pair_source_pdfs")
    parser.add_argument("--output", type=Path, default=RESULTS / "verified_pair_cases.jsonl")
    parser.add_argument("--receipt", type=Path, default=RESULTS / "pair_source_receipt.json")
    args = parser.parse_args()
    run(args.candidates, args.pdfs, args.output, args.receipt)


if __name__ == "__main__":
    main()
