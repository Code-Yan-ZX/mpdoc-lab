"""Freeze within-document full-table and printed-endpoint count pairs from original PDFs."""

import argparse
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import time

import pymupdf

from src.t079.cohort import PUBTABLES, Table, candidate_pages, normalized, open_source, tokens
from src.t080.cohort import annotated_row, locations, part_word_index, pdf_identity
from src.t081.count_sources import AGGREGATE
from src.t081.pair_candidates import ART, ROOT, digest
from src.t081.verify_sources import observed_slot, read_jsonl, write_text
from src.t082.cohort import as_lines, mark_history, own_history, source_order


OUT = ROOT / "research/results/T083"
STORE = ART / "T083/sources"
ORIGINALS = STORE / "pdfs"
RECEIPTS = STORE / "source_receipts"
SEED = "t083-printed-endpoint-20261202-v1"
AUDIT_DATE = "2026-12-02"
LITERAL = re.compile(r"\d{1,4}(?:\.\d{1,4})?")
CAPTION = re.compile(r"^\s*(?:TABLE|Table|table)\s+(\d+[A-Za-z]?)(?:\b|[.\s:])")
MAX_ROWS = 90
CONFIRMATION_SIZE = 40
SOURCE_BATCH = 64


def parsed_tables(raw_tables):
    for raw in raw_tables:
        # PMC serial labels occasionally include a full stop or colon.
        markup = raw["original_markup"]
        markup = re.sub(r"(<label>\s*Table\s+\d+[A-Za-z]?)\s*[:.]\s*(</label>)", r"\1\2", markup, count=1, flags=re.I)
        table = Table.read(raw if markup == raw["original_markup"] else dict(raw, original_markup=markup))
        if table is not None:
            yield table, raw


def proposals(tables):
    names = Counter(normalized(table.name) for table, _ in tables)
    for table, raw in tables:
        count = len(table.grid) - table.first_data
        pages = sorted(table.pages)
        if (not 2 <= len(pages) <= 4 or len(pages) != len(table.parts)
                or pages != list(range(pages[0], pages[-1] + 1)) or not 7 <= count <= MAX_ROWS
                or names[normalized(table.name)] != 1):
            continue
        body = list(range(table.first_data, len(table.grid)))
        literals = defaultdict(list)
        header = {normalized(v) for row in table.grid[:table.first_data] for v in row}
        for row in body:
            for column, text in enumerate(table.grid[row]):
                if LITERAL.fullmatch(normalized(text)) and normalized(text) not in header:
                    literals[normalized(text)].append((row, column))
        for literal, occurrences in literals.items():
            rows = sorted({row for row, _ in occurrences})
            if not 3 <= len(rows) <= count - 2:
                continue
            if any(len(cell["row_nums"]) > 1 and normalized(cell["xml_text_content"]) == literal for cell in table.cells):
                continue
            if any(AGGREGATE.fullmatch(normalized(v)) for i in rows for v in table.grid[i]):
                continue
            rank = (abs(count - 22), abs(len(rows) - 5), pages[0], table.name.casefold(), literal)
            yield rank, table, raw, literal, dict((row, [c for i, c in occurrences if i == row]) for row in rows)


def preflight(item):
    order, path = item
    pmcid = path.name.partition("_")[0]
    split = path.parent.parent.name
    rec = {"id": pmcid, "source_order": order, "annotation_source": str(path), "annotation_split": split}
    try:
        data = path.read_bytes()
        rec["annotation_sha256"] = hashlib.sha256(data).hexdigest()
        options = list(proposals(list(parsed_tables(json.loads(data)))))
        rec["projected_options"] = len(options)
        rec["projected_tables"] = sorted({p[1].name for p in options})
        rec["status"] = "projected" if options else "no_projected_endpoint_pair"
    except (OSError, ValueError, IndexError, TypeError, KeyError) as exc:
        rec.update(status="annotation_error", detail=str(exc))
    return rec


def history(workers):
    ids, hashes, prior = own_history(workers)
    t082 = ART / "T082"
    old_paths = sorted(path for folder in (t082 / "source_pdfs", t082 / "numeric_source_pdfs")
                       for path in folder.glob("PMC*.pdf"))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for path, (pdf_hash, first_hash) in zip(old_paths, pool.map(pdf_identity, old_paths, chunksize=3)):
            ids.add(path.stem)
            hashes["byte"].add(pdf_hash)
            if first_hash:
                hashes["first"].add(first_hash)
    manifests = [OUT.parent / "T082" / f"count_{key}.jsonl" for key in ("smoke", "validation", "full", "validation_v1_partial")]
    for path in manifests:
        for case in read_jsonl(path):
            ids.add(case["id"])
            hashes["byte"].add(case["pdf_sha256"])
            if case.get("first_page_sha256"):
                hashes["first"].add(case["first_page_sha256"])
    idx = ART / "T079/corpus/historical_pdf_index.jsonl"
    for row in read_jsonl(idx):
        pmcid = re.search(r"\bPMC\d+\b", Path(row["path"]).name, re.I)
        if pmcid:
            ids.add(pmcid.group().upper())
    prior.update(t082_cached_originals=len(old_paths), t082_manifests={str(path): digest(path) for path in manifests},
                 comprehensive_id_count=len(ids), comprehensive_pdf_hash_count=len(hashes["byte"]),
                 comprehensive_first_page_hash_count=len(hashes["first"]), historical_index_sha256=digest(idx))
    return ids, hashes, prior


def exact_label_location(index, label, source_row):
    needle = tokens(label)
    hits = locations(index, needle) if needle else []
    if len(hits) != 1:
        return None
    part, _, _, bounds, _ = hits[0]
    same_page = part["page_num"] + 1 == source_row["page"]
    margin = max(12, min(30, bounds.height * .85))
    aligns = bounds.y0 - margin <= source_row["bbox"][1] <= bounds.y1 + margin
    return list(bounds) if same_page and aligns else None


def literal_witness(page, raw_box, body_box, literal):
    """Preserve the originating PDF word boxes for a source-annotated qualified row."""
    region = pymupdf.Rect(raw_box)
    body = pymupdf.Rect(body_box)
    center = (body.y0 + body.y1) / 2
    clip = region & pymupdf.Rect(region.x0, body.y0 - 7, region.x1, body.y1 + 7)
    words = page.get_text("words", clip=clip)
    hits = [list(word[:4]) for word in words if normalized(word[4]) == literal
            and abs((word[1] + word[3]) / 2 - center) <= max(8, body.height * .6)]
    return hits


def measure_layout(doc, parts, table_name):
    suffix = table_name.split()[-1].casefold()
    found = []
    for part in parts:
        page = doc[part["page"] - 1]
        for line in page.get_text("dict")["blocks"]:
            for block in line.get("lines", ()):
                value = "".join(span["text"] for span in block["spans"]).strip()
                match = CAPTION.match(value)
                if not match or match.group(1).casefold() != suffix:
                    continue
                bx = block["bbox"]
                region = part["bbox"]
                if bx[2] < region[0] - 12 or bx[0] > region[2] + 12:
                    continue
                if -2 <= region[1] - bx[3] <= 75:
                    found.append((part["page"], "above", round(region[1] - bx[3], 2)))
                if -2 <= bx[1] - region[3] <= 75:
                    found.append((part["page"], "below", round(bx[1] - region[3], 2)))
    head = any(page == parts[0]["page"] and pos == "above" for page, pos, _ in found)
    tail = any(page == parts[-1]["page"] and pos == "below" for page, pos, _ in found)
    layout = "above_and_below" if head and tail else "above_start" if head else "below_end" if tail else "other_caption_placement"
    first = doc[0].get_text()
    cureus = bool(re.search(r"(?:10\.7759/cureus|\bCureus\b.{0,10}\d+\(\d+\))", first, re.I) or
                  "cureus" in str(doc.metadata.get("creator", "")).casefold())
    return layout, found, cureus


def make_verified_pair(doc, proposal, table_cache, row_cache, literal_cache):
    _, table, raw, literal, qualified = proposal
    scope_pages = sorted(table.pages)
    windows = candidate_pages(max(1, scope_pages[0] - 1), min(len(doc), scope_pages[-1] + 1))
    if not windows or scope_pages[-1] > len(doc):
        return None, "outside_original_pdf"
    if table.name not in table_cache:
        parts = []
        try:
            for part in sorted(table.parts, key=lambda p: p["page_num"]):
                page = part["page_num"] + 1
                index = part["page_object_num"]
                record = {"id": f"P{page:03d}S{index:02d}", "page": page, "table_part": index, "bbox": part["pdf_bbox"]}
                if doc[page-1].rotation:
                    raise ValueError("rotated source page")
                observed_slot(doc[page-1], record, raw)
                parts.append(record)
        except (IndexError, ValueError, RuntimeError):
            table_cache[table.name] = None
        else:
            index = part_word_index(doc, table)
            freq = Counter(value for row in table.grid for value in {normalized(v) for v in row})
            table_cache[table.name] = (parts, index, freq)
    packet = table_cache[table.name]
    if packet is None:
        return None, "annotated_part_not_verified_on_original"
    parts, source_index, frequency = packet
    part_by_page = {part["page"]: part for part in parts}
    gold = []
    for row in range(table.first_data, len(table.grid)):
        columns = qualified.get(row, [i for i, cell in enumerate(table.grid[row]) if cell.strip()])
        columns = sorted(columns, key=lambda c: (len(tokens(table.grid[row][c])), c))
        selected = None
        for column in columns:
            key = table.name, row, column
            if key not in row_cache:
                row_cache[key] = annotated_row(doc, table, row, column, source_index, frequency)
            anchor = row_cache[key]
            if anchor is None:
                continue
            witnesses = []
            if row in qualified:
                part = part_by_page[anchor["page"]]
                evidence_key = (anchor["page"], tuple(part["bbox"]), tuple(anchor["bbox"]), literal)
                if evidence_key not in literal_cache:
                    literal_cache[evidence_key] = literal_witness(doc[anchor["page"] - 1], part["bbox"], anchor["bbox"], literal)
                witnesses = literal_cache[evidence_key]
                if not witnesses:
                    continue
            selected = dict(anchor, qualifies=row in qualified, cell_bboxes=witnesses)
            gold.append(selected)
            break
        if row in qualified and selected is None:
            return None, "unverified_qualifying_row_or_literal"
    if len({(row["page"], tuple(row["bbox"])) for row in gold}) != len(gold):
        return None, "ambiguous_source_row_bboxes"
    quals = [row for row in gold if row["qualifies"]]
    if len({row["page"] for row in quals}) < 2 or sorted(row["page"] for row in gold) != [row["page"] for row in gold]:
        return None, "qualifiers_not_split_over_monotone_pages"
    endpoints = []
    for row in gold:
        page = row["page"]
        source_row = row["published_row"] - 1
        prefix_count = sum(q["published_row"] <= row["published_row"] for q in quals)
        same_page_later = sum(q["page"] == page and q["published_row"] > row["published_row"] for q in quals)
        if page >= scope_pages[-1] or not 1 <= prefix_count < len(quals):
            continue
        for col, label in enumerate(table.grid[source_row]):
            label = " ".join(label.split())
            if (frequency[normalized(label)] != 1 or not label or not any(c.isalpha() for c in label)
                    or '"' in label or not 1 <= len(tokens(label)) <= 11 or len(label) > 92
                    or AGGREGATE.fullmatch(normalized(label))):
                continue
            label_box = exact_label_location(source_index, label, row)
            if label_box:
                # Prefer a within-segment exclusion when there is a physically later qualified row.
                key = (not same_page_later, col != 0, abs(prefix_count - len(quals) / 2), len(label), source_row, label)
                endpoints.append((key, row, label, label_box))
    if not endpoints:
        return None, "no_unique_printed_endpoint_with_a_changed_cross_page_answer"
    _, endpoint, label, label_box = min(endpoints, key=lambda e: e[0])
    layout, captions, cureus = measure_layout(doc, parts, table.name)
    for row in gold:
        row["id"] = f"R{row['published_row']:03d}"
    questions = []
    for bounded in (False, True):
        qid = "prefix" if bounded else "full"
        description = f' in {table.name}'
        if bounded:
            description += f' from the beginning through the row labeled "{label}" (inclusive)'
        question = (f'How many data rows{description} contain a cell whose complete entry is exactly "{literal}"? '
                    'Exclude headers and captions.')
        rows = [dict(row, in_scope=(not bounded or row["published_row"] <= endpoint["published_row"])) for row in gold]
        active = [part for part in parts if not bounded or part["page"] <= endpoint["page"]]
        scope = {"pages": [part["page"] for part in active], "table_parts": active, "scope_kind": qid,
                 "endpoint": {"label": label, "page": endpoint["page"], "bbox": label_box, "id": endpoint["id"]} if bounded else None}
        questions.append({"qid": qid, "question": question, "table": table.name,
                          "predicate": {"complete_entry_anywhere": literal}, "rows": rows, "scope": scope,
                          "answer": sum(row["in_scope"] and row["qualifies"] for row in rows),
                          "gold_active_slot_ids": [part["id"] for part in active],
                          "in_scope_ids": [row["id"] for row in rows if row["in_scope"]]})
    return {"pages": windows, "questions": questions, "caption_layout": layout, "caption_evidence": captions,
            "cureus": cureus, "body_rows": len(table.grid) - table.first_data, "source_mapped_body_rows": len(gold),
            "qualified_same_endpoint_page_after_endpoint": any(q["page"] == endpoint["page"] and q["published_row"] > endpoint["published_row"] for q in quals),
            "scope_part_count": len(parts)}, "eligible"


def verify(preview):
    receipt = RECEIPTS / f"{preview['id']}.json"
    if receipt.is_file():
        previous = json.loads(receipt.read_text())
        if previous["source"] != preview:
            raise ValueError(f"Source receipt inventory mismatch for {preview['id']}")
        return previous
    path = Path(preview["annotation_source"])
    outcome = {"source": preview, "status": "source_error", "case": None}
    try:
        if digest(path) != preview["annotation_sha256"]:
            return outcome | {"status": "annotation_fingerprint_changed"}
        tables = list(parsed_tables(json.loads(path.read_text())))
        options = sorted(proposals(tables), key=lambda proposal: proposal[0])
        # A second request handles transient archival failures without persistently probing a missing URL.
        original, url = open_source(preview["id"], ORIGINALS)
        if original is None:
            time.sleep(.15)
            original, url = open_source(preview["id"], ORIGINALS)
        if original is None:
            outcome["status"] = "original_pdf_unavailable"
        else:
            candidate, failures = None, Counter()
            with pymupdf.open(original) as doc:
                t_cache, r_cache, l_cache = {}, {}, {}
                for number, proposal in enumerate(options, 1):
                    candidate, reason = make_verified_pair(doc, proposal, t_cache, r_cache, l_cache)
                    if candidate:
                        candidate["source_proposal_ordinal"] = number
                        break
                    failures[reason] += 1
                if candidate:
                    candidate.update(pdf=str(original), source_url=url, total_pdf_pages=len(doc),
                                     document_title=(doc.metadata.get("title") or "").strip(),
                                     publisher_archive=f"https://pmc.ncbi.nlm.nih.gov/articles/{preview['id']}/",
                                     annotation_dataset=PUBTABLES)
            if candidate:
                identity, first = pdf_identity(original)
                outcome.update(status="eligible", case=preview | candidate | {"pdf_sha256": identity, "first_page_sha256": first})
            else:
                outcome["status"] = "original_pdf_not_verified_for_pair"
            outcome["proposal_failures"] = failures
    except (OSError, ValueError, RuntimeError, IndexError, KeyError, TypeError) as exc:
        outcome.update(status="source_error", detail=str(exc))
    write_text(receipt, json.dumps(outcome, ensure_ascii=False, sort_keys=True) + "\n")
    return outcome


def selection(admitted, confirmation_count):
    strata = defaultdict(deque)
    for case in admitted:
        key = (case["cureus"], case["caption_layout"], "2" if case["scope_part_count"] == 2 else "3-4")
        strata[key].append(case)
    # Keep the source ordering within each layout but cover every observed layout in rounds.
    ordered = []
    while strata:
        for key in sorted(strata):
            ordered.append(strata[key].popleft())
        strata = {key: cases for key, cases in strata.items() if cases}
    return ordered[:confirmation_count], ordered[confirmation_count:]


def public(cases):
    fields = ("id", "pdf", "pdf_sha256", "pages")
    return [dict({field: case[field] for field in fields},
                 questions=[{key: q[key] for key in ("qid", "question")} for q in case["questions"]]) for case in cases]


def freeze_partition(name, rows):
    key = OUT / f"source_{name}.jsonl"
    inputs = OUT / f"source_{name}_input.jsonl"
    for path, encoded in ((key, as_lines(rows)), (inputs, as_lines(public(rows)))):
        if path.exists():
            if path.read_text() != encoded:
                raise ValueError(f"Frozen partition would change: {path}")
        else:
            write_text(path, encoded)
    return {"pdfs": len(rows), "questions": 2 * len(rows), "scorer_manifest_sha256": digest(key),
            "input_manifest_sha256": digest(inputs), "official_splits": Counter(c["annotation_split"] for c in rows),
            "caption_layouts": Counter(c["caption_layout"] for c in rows),
            "non_cureus": sum(not c["cureus"] for c in rows),
            "three_or_four_segment_targets": sum(c["scope_part_count"] >= 3 for c in rows),
            "beyond_endpoint_qualifiers_on_endpoint_page": sum(c["qualified_same_endpoint_page_after_endpoint"] for c in rows)}


def freeze(confirmation, remaining, attempts, inventory, history_info, confirmation_prefix):
    filenames = {name: freeze_partition(name, rows) for name, rows in (("confirmation", confirmation), ("remaining", remaining))}
    source_ledger = OUT / "source_attempts.jsonl"
    write_text(source_ledger, as_lines(attempts))
    paths_count, prior_count, split_counts = inventory
    summary = {"seed": SEED, "audit_date_asia_shanghai": AUDIT_DATE,
               "full_annotation_universe": paths_count, "prior_id_exclusions": prior_count,
               "annotation_rows_scanned": paths_count - prior_count, "source_attempts": len(attempts),
               "source_statuses": Counter(a["status"] for a in attempts), "annotation_statuses": split_counts,
               "admitted": len(confirmation) + len(remaining), "splits": filenames, "historical_exclusions": history_info,
               "official_test_annotation_rows_scanned": sum(count for key, count in split_counts.items() if key.startswith("test:")),
               "official_test_projected": split_counts["test:projected"], "confirmation_source_prefix": confirmation_prefix,
               "source_attempts_sha256": digest(source_ledger), "annotation_inventory_sha256": digest(OUT / "source_inventory.jsonl"),
               "identity_overlap": {"prior_pmcid": 0, "prior_pdf_sha256": 0, "prior_first_page_sha256": 0,
                                    "between_confirmation_and_remaining": 0},
               "disclaimer": "Candidate pages contain both gold table pages and available adjacent pages. Only original-PDF-verified qualifying rows are included in gold. Nonqualifying rows with no unique native witness can be omitted. Rotation-free stem pages and exact unmerged numeric values required.",
               "selection": "Official PubTables-v2 test originals only. In independent seeded SHA256 order, take the first batch of 64 and extend by 64 if needed to reach 40 admitted. Within that prefix, iterate round robin by Cureus indicator, caption location, and two versus three/four target pages until 40 are reserved. All other admitted test PDFs form the remaining denominator. Validation and training annotation projections only describe availability."}
    write_text(OUT / "source_receipt.json", json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=20)
    args = parser.parse_args()
    RECEIPTS.mkdir(parents=True, exist_ok=True)
    ORIGINALS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    ids, hashes, hist = history(min(args.workers, 12))
    paths = source_order()
    # Preserve the official split order, with an independent within-split study seed.
    split_order = {"test": 0, "val": 1, "train": 2}
    paths.sort(key=lambda p: (split_order[p.parent.parent.name], hashlib.sha256(f"{SEED}|{p.name}".encode()).digest()))
    unknown = [(i, path) for i, path in enumerate(paths, 1) if path.name.partition("_")[0] not in ids]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        inventory = list(pool.map(preflight, unknown, chunksize=25))
    write_text(OUT / "source_inventory.jsonl", as_lines(inventory))
    projected = [row for row in inventory if row["status"] == "projected" and row["annotation_split"] == "test"]
    print(f"Official test projection: {len(projected)} PDFs, from an annotation inventory of {len(inventory)} unseen PDFs", flush=True)
    # Resolve the network stage concurrently, then consume saved decisions in frozen order.
    attempts, admitted, confirmation = [], [], []
    confirmation_prefix = None
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0, len(projected), SOURCE_BATCH):
            for event in pool.map(verify, projected[start:start + SOURCE_BATCH], chunksize=1):
                case = event["case"]
                if case and not mark_history(case, hashes):
                    event = event | {"status": "duplicate_pdf_bytes_or_first_page", "case": None}
                    case = None
                attempts.append({key: value for key, value in event.items() if key != "case"})
                if case:
                    admitted.append(case)
                    if len(admitted) == 1:
                        write_text(STORE / "schema_example.json", json.dumps(case, indent=2, ensure_ascii=False) + "\n")
            print(f"Checked {len(attempts)}/{len(projected)} originals; admitted {len(admitted)}", flush=True)
            if not confirmation and len(admitted) >= CONFIRMATION_SIZE:
                confirmation = selection(admitted, CONFIRMATION_SIZE)[0]
                confirmation_prefix = len(attempts)
                write_text(OUT / "source_confirmation_receipt.json", json.dumps(
                    freeze_partition("confirmation", confirmation) | {"confirmation_source_prefix": confirmation_prefix,
                                                                      "audit_date_asia_shanghai": AUDIT_DATE,
                                                                      "seed": SEED},
                    ensure_ascii=False, indent=2, sort_keys=True) + "\n")
                print(f"Frozen confirmation PDFs: {len(confirmation)}", flush=True)
    if not confirmation:
        raise ValueError(f"Only {len(admitted)} official test PDFs qualified for the paired study")
    reserved = {row["id"] for row in confirmation}
    remaining = [row for row in admitted if row["id"] not in reserved]
    states = Counter(f"{row['annotation_split']}:{row['status']}" for row in inventory)
    freeze(confirmation, remaining, attempts, (len(paths), len(paths) - len(unknown), states), hist, confirmation_prefix)


if __name__ == "__main__":
    main()
