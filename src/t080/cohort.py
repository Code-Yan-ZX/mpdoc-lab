"""Select previously unused original articles with continued tables and visible distractors."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib
from itertools import repeat
import json
from pathlib import Path
import re

import pymupdf

from src.t079 import cohort as source
from src.t079 import interval


ROOT = Path(__file__).resolve().parents[2]
ART = ROOT.parent / "artifacts/T080"
PREVIOUS = ROOT.parent / "artifacts/T079/corpus"
ANNOTATIONS = PREVIOUS / "pubtablesv2/Full Documents"
OUT = ROOT / "research/results/T080"
ROW_LIMIT = 56


def header_key(text):
    text = source.normalized(text)
    text = re.sub(r"\s*\(\s*n\s*=\s*\d+\s*\)\s*$", "", text)
    text = re.sub(r"\bp[\s-]*value\b", "p-value", text)
    text = re.sub(r"\bage\s*\(\s*(?:years?|yrs?)\s*\)", "age", text)
    return text.strip(" .:")


def useful_predicates(inside, outside, header):
    for phrase, predicate, imbalance in source.predicates(inside, outside):
        quoted = re.fullmatch('is exactly "(.*)"', phrase)
        if quoted:
            value = source.normalized(quoted[1]); key = source.normalized(header)
            if value == key or (value in key and re.match(r"^(?:n\s*=|total|no\.|number)", value)):
                continue
        yield phrase, predicate, imbalance


def shared_cells(target, adjacent, inside, outside):
    sets = [[set(map(source.normalized, table.grid[i])) for i in positions]
            for table, positions in ((target, inside), (adjacent, outside))]
    frequencies = [Counter(term for terms in rows for term in terms) for rows in sets]
    headings = {source.normalized(cell) for table in (target, adjacent) for cell in table.header}
    for keyword in frequencies[0].keys() & frequencies[1].keys():
        if (keyword in headings or not 2 <= len(keyword) <= 28 or len(keyword.split()) > 4
                or not any(c.isalpha() for c in keyword)
                or re.match(r"^(?:n\s*[=/:]|total|missing|not (?:reported|applicable)|n/a|na\b|nr\b)", keyword)):
            continue
        n_in, n_out = (f[keyword] for f in frequencies)
        if not 2 <= n_in <= len(inside) - 2 or not 1 <= n_out < len(outside):
            continue
        original = next(value for i in inside for value in target.grid[i] if source.normalized(value) == keyword)
        yield keyword, original.strip(), abs(len(inside) - 2 * n_in)


def whole_proposals(tables, mode):
    for target in tables:
        if not 2 <= len(target.pages) <= 4:
            continue
        inside = list(range(target.first_data, len(target.grid)))
        if not 5 <= len(inside) < ROW_LIMIT:
            continue
        for adjacent in tables:
            if target is adjacent or len(adjacent.pages) > 3:
                continue
            outside = list(range(adjacent.first_data, len(adjacent.grid)))
            jointly_visible = target.pages | adjacent.pages
            pages = source.candidate_pages(min(jointly_visible), max(jointly_visible))
            if (not pages or len(inside) + len(outside) > ROW_LIMIT or len(outside) < 2
                    or min(abs(a - b) for a in target.pages for b in adjacent.pages) > 1):
                continue
            if mode == "categorical":
                for value, original, imbalance in shared_cells(target, adjacent, inside, outside):
                    entries = [(inside, target, None, True), (outside, adjacent, None, False)]
                    def predicate(row, term=value):
                        return any(source.normalized(cell) == term for cell in row)
                    key = (not bool(target.pages & adjacent.pages), abs(25 - len(inside) - len(outside)), imbalance,
                           target.name, "any data cell", value)
                    yield key, target, entries, "any data cell", pages, original, f'is exactly "{original}"', predicate
                continue
            for column, heading in enumerate(target.header):
                key = header_key(heading)
                if not key or len(heading) > 65 or source.IDENTIFIER_COLUMN.fullmatch(key):
                    continue
                if sum(header_key(header) == key for header in target.header) != 1:
                    continue
                other_columns = [i for i, header in enumerate(adjacent.header) if header_key(header) == key]
                if len(other_columns) != 1:
                    continue
                other_column = other_columns[0]
                candidate_values = [target.grid[i][column] for i in inside]
                distractor_values = [adjacent.grid[i][other_column] for i in outside]
                if not all(candidate_values) or not all(distractor_values):
                    continue
                entries = [(inside, target, column, True), (outside, adjacent, other_column, False)]
                for phrase, predicate, imbalance in useful_predicates(candidate_values, distractor_values, heading):
                    key = (not bool(target.pages & adjacent.pages), abs(25 - len(inside) - len(outside)),
                           imbalance, target.name, source.normalized(heading), phrase)
                    yield key, target, entries, heading.strip(), pages, None, phrase, predicate


def part_word_index(pdf, table):
    data = []
    for part in table.parts:
        page = pdf[part["page_num"]]
        if page.rotation != 0:
            return []
        region = pymupdf.Rect(part["pdf_bbox"])
        words = page.get_text("words", clip=region + (-2, -2, 2, 2))
        orders = [words, sorted(words, key=lambda word: (round(word[1] / 3), word[0]))]
        modes = []
        for order in orders:
            terms, rectangles, starts = [], [], defaultdict(list)
            for x0, y0, x1, y1, word, *_ in order:
                for term in source.tokens(word):
                    starts[term].append(len(terms))
                    terms.append(term)
                    rectangles.append((x0, y0, x1, y1))
            modes.append((terms, rectangles, starts))
        data.append((part, page.rect, region, modes))
    return data


def locations(index, needle):
    results = {}
    for part, page_rectangle, region, modes in index:
        for terms, rectangles, starts in modes:
            for position in starts.get(needle[0], ()):
                stop = position + len(needle)
                if terms[position:stop] != needle:
                    continue
                boxes = rectangles[position:stop]
                if max(box[3] for box in boxes) - min(box[1] for box in boxes) > 95:
                    continue
                bounds = pymupdf.Rect(boxes[0])
                for box in boxes[1:]:
                    bounds |= pymupdf.Rect(box)
                top = boxes[0]
                k = (part["page_num"], part["page_object_num"], round(top[0]), round(top[1]))
                results[k] = (part, page_rectangle, region, bounds, modes[0][0])
    return list(results.values())


def annotated_row(pdf, table, row, column, index, label_frequency):
    value = table.grid[row][column]
    value_terms = source.tokens(value)
    candidates = []
    for position, text in enumerate(table.grid[row]):
        tokens = source.tokens(text)
        if position == column or not 1 <= len(tokens) <= 45 or label_frequency[source.normalized(text)] != 1:
            continue
        candidates.append((not any(term.isalpha() for term in tokens), position, text, tokens))
    for _, _, text, tokens in sorted(candidates):
        lengths = list(dict.fromkeys([len(tokens), min(len(tokens), 8), min(len(tokens), 6), min(len(tokens), 4)]))
        for length in lengths:
            prefix = tokens[:length]
            hits = locations(index, prefix)
            if len(hits) != 1:
                continue
            part, rectangle, region, box, part_terms = hits[0]
            band = pymupdf.Rect(region.x0, box.y0 - 4, region.x1, box.y1 + 4) & rectangle
            band_terms = source.tokens(pdf[part["page_num"]].get_textbox(band))
            if source.includes_tokens(band_terms, value_terms):
                match = "pdf_row_band"
            elif source.includes_tokens(part_terms, value_terms):
                match = "published_row_pdf_part"
            else:
                merged = any(row in cell["row_nums"] and column in cell["column_nums"]
                             and len(cell["row_nums"]) > 1 for cell in table.cells)
                if not merged or not any(source.includes_tokens(item[3][0][0], value_terms) for item in index):
                    continue
                match = "published_merged_cell"
            return {
                "id": " ".join(text.split()), "label": " ".join(text.split()), "page": part["page_num"] + 1,
                "table": table.name, "table_part": part["page_object_num"], "value": " ".join(value.split()),
                "bbox": list(box), "x_fraction": round((box.x0 + box.x1) / (2 * rectangle.width), 5),
                "y_fraction": round((box.y0 + box.y1) / (2 * rectangle.height), 5),
                "published_row": row + 1, "source_anchor": " ".join(prefix),
                "anchor_is_prefix": length != len(tokens), "pdf_value_matching": match,
            }
    return None


def compact_source_rows(pdf, entries, qualifies, printed_category, cached_tables, cached_rows):
    records = []
    for indices, table, column, in_scope in entries:
        if table.name not in cached_tables:
            cached_tables[table.name] = (part_word_index(pdf, table),
                                          Counter(label for row in table.grid for label in set(map(source.normalized, row))))
        for position in indices:
            if column is None:
                raw_row = table.grid[position]
                is_qualified = qualifies(raw_row)
                candidate_columns = [i for i, cell in enumerate(raw_row) if cell.strip() and
                    (not is_qualified or source.normalized(cell) == source.normalized(printed_category))]
                candidate_columns = sorted(candidate_columns, key=lambda i: (len(source.tokens(raw_row[i])), i))
            else:
                is_qualified = qualifies(table.grid[position][column])
                candidate_columns = [column]
            rec = None
            for witness_column in candidate_columns:
                rkey = (table.name, position, witness_column)
                if rkey not in cached_rows:
                    cached_rows[rkey] = annotated_row(pdf, table, position, witness_column, *cached_tables[table.name])
                rec = cached_rows[rkey]
                if rec is not None:
                    break
            if rec is None:
                return []
            records.append(dict(rec, in_scope=in_scope, qualifies=is_qualified))
    return records


def build_case(pdf, proposal, kind, cached_tables, cached_rows):
    _, target, entries, header, pages, printed_category, criterion, predicate = proposal
    if max(pages) > len(pdf):
        return None
    records = compact_source_rows(pdf, entries, predicate, printed_category, cached_tables, cached_rows)
    if not records or len({(r["page"], tuple(r["bbox"])) for r in records}) != len(records):
        return None
    cells = {(r["in_scope"], r["qualifies"]) for r in records}
    if len(cells) != 4 or len({r["page"] for r in records if r["in_scope"] and r["qualifies"]}) < 2:
        return None
    # Neutral IDs follow only physical order, never gold membership or table name.
    records.sort(key=lambda r: (r["page"], r["y_fraction"], r["x_fraction"]))
    for n, row in enumerate(records, 1):
        row["id"] = f"R{n:03d}"
    members = [row for row in records if row["in_scope"]]
    parts = []
    for part in sorted(target.parts, key=lambda raw: (raw["page_num"], raw["page_object_num"])):
        number = part["page_num"] + 1
        part_rows = sorted((row for row in members if row["page"] == number and row["table_part"] == part["page_object_num"]),
                           key=lambda row: row["published_row"])
        if not part_rows:
            if kind == "table":
                return None
            continue
        width, height = pdf[number - 1].rect.width, pdf[number - 1].rect.height
        x0, y0, x1, y1 = part["pdf_bbox"]
        parts.append({"page": number, "table_part": part["page_object_num"],
                      "bbox": [x0, y0, x1, y1], "fractional_bbox": [x0 / width, y0 / height, x1 / width, y1 / height],
                      "first_id": part_rows[0]["id"], "last_id": part_rows[-1]["id"]})
    scope_pages = sorted({p["page"] for p in parts})
    if len(scope_pages) < 2:
        return None
    ranges = []
    for page in scope_pages:
        active = None
        for row in (r for r in records if r["page"] == page):
            if not row["in_scope"]:
                active = None
            elif active is None:
                active = {"page": page, "first_id": row["id"], "last_id": row["id"]}
                ranges.append(active)
            else:
                active["last_id"] = row["id"]
    scope = {"pages": scope_pages, "table_parts": parts, "ranges": ranges,
             "description": f"Use {target.name} and its continuation only."}
    if printed_category is None:
        question = f'How many data rows in {target.name} have an entry that {criterion} in the "{header}" column?'
    else:
        question = (f'How many data rows in {target.name} contain a cell whose complete entry {criterion} '
                    'ignoring capitalization? A vertically merged cell applies to each data row it spans.')
    rec = {"question": question, "pages": pages, "scope": scope, "rows": records,
           "answer": sum(r["in_scope"] and r["qualifies"] for r in records), "table": target.name,
           "predicate": {"column": header, "criterion": criterion, "complete_entry_anywhere": printed_category}, "scope_kind": kind,
           "in_scope_ids": [r["id"] for r in members]}
    if kind == "row_interval":
        rec = interval.annotate(rec)
    return rec


def collect(path, folder, kind, mode):
    tables = [table for raw in json.loads(path.read_text()) if (table := source.Table.read(raw)) is not None]
    if kind == "table":
        proposals = sorted(whole_proposals(tables, mode), key=lambda proposal: proposal[0])
    else:
        proposals = list(interval.proposals(tables, source.make_proposals))
        proposals = [p for p in proposals if not source.IDENTIFIER_COLUMN.fullmatch(p[3])]
    if not proposals:
        return None
    pmcid = path.name.split("_")[0]
    local, url = source.open_source(pmcid, folder)
    if local is None:
        return None
    try:
        with pymupdf.open(local) as doc:
            table_cache, row_cache = {}, {}
            for proposal in proposals:
                rec = build_case(doc, proposal, kind, table_cache, row_cache)
                if rec is None:
                    continue
                text = re.sub(r"[^\w]", "", doc[0].get_text(sort=True).casefold())
                first_digest = hashlib.sha256(text.encode()).hexdigest() if len(text) >= 100 else None
                return dict(rec, id=pmcid, pdf=str(local), source_url=url, pdf_sha256=source.digest(local),
                            publisher_archive=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                            document_title=(doc.metadata.get("title") or "").strip(), total_pdf_pages=len(doc),
                            first_page_sha256=first_digest, annotation_source=str(path),
                            annotation_sha256=source.digest(path), annotation_split=path.parent.parent.name,
                            annotation_dataset=source.PUBTABLES)
    except (IndexError, ValueError, RuntimeError):
        return None
    return None


def load_previous():
    historical = [json.loads(line) for line in (PREVIOUS / "historical_pdf_index.jsonl").read_text().splitlines()]
    formal = [json.loads(line) for line in (ROOT / "research/results/T079/cohort.jsonl").read_text().splitlines()]
    previous_ids = {path.stem for path in (PREVIOUS / "pubtablesv2/pdfs").glob("*.pdf")}
    previous_ids.update(row["id"] for row in formal)
    previous_bytes = {row["sha256"] for row in historical} | {row["pdf_sha256"] for row in formal}
    previous_first = {row["firstpage_sha256"] for row in historical if row.get("firstpage_sha256")}
    previous_first.update(row["first_page_sha256"] for row in formal if row.get("first_page_sha256"))
    return previous_ids, previous_bytes, previous_first


def pdf_identity(path):
    with pymupdf.open(path) as document:
        text = re.sub(r"[^\w]", "", document[0].get_text(sort=True).casefold())
        first = hashlib.sha256(text.encode()).hexdigest() if len(text) >= 100 else None
    return source.digest(path), first


def scope_ranges(case):
    parts = case["scope"]["table_parts"]
    for part in parts:
        native = sorted((r for r in case["rows"] if r["in_scope"] and r["page"] == part["page"]
                         and r["table_part"] == part["table_part"]), key=lambda r: r["published_row"])
        keys = [row["id"] for row in native]
        if not keys or keys != sorted(keys) or [keys[0], keys[-1]] != [part["first_id"], part["last_id"]]:
            raise ValueError("Table-part order conflicts with its physical row anchors")
    ranges = []
    for page in case["pages"]:
        active = None
        for row in (r for r in case["rows"] if r["page"] == page):
            if not row["in_scope"]:
                active = None
            elif active is None:
                active = {"page": page, "first_id": row["id"], "last_id": row["id"]}
                ranges.append(active)
            else:
                active["last_id"] = row["id"]
    recovered = {r["id"] for span in ranges for r in case["rows"] if r["page"] == span["page"]
                 and span["first_id"] <= r["id"] <= span["last_id"]}
    physical_parts = {r["id"] for span in parts for r in case["rows"] if r["page"] == span["page"]
                      and span["first_id"] <= r["id"] <= span["last_id"]}
    actual = {r["id"] for r in case["rows"] if r["in_scope"]}
    if recovered != actual or recovered != set(case["in_scope_ids"]):
        raise ValueError("Inclusive range union fails to recover source scope")
    if physical_parts != actual:
        raise ValueError("Interleaved table parts are not isolated by inclusive row ranges")
    return ranges


def freeze(pools, output, receipt, target):
    if output.exists() or receipt.exists():
        raise FileExistsError("T080 cohort is already frozen")
    earlier_ids, hashes, first_hashes = load_previous()
    previous_files = sorted((PREVIOUS / "pubtablesv2/pdfs").glob("*.pdf"))
    with ProcessPoolExecutor(max_workers=12) as pool:
        for byte_hash, page_hash in pool.map(pdf_identity, previous_files):
            hashes.add(byte_hash)
            if page_hash:
                first_hashes.add(page_hash)
    previous_count = {"pmcids": len(earlier_ids), "unique_byte_sha256": len(hashes),
                      "unique_first_page_sha256": len(first_hashes), "cached_t079_pdfs": len(previous_files)}
    output.parent.mkdir(parents=True, exist_ok=True)
    selected, exclusions = [], []
    for path in pools:
        for line in path.read_text().splitlines():
            case = json.loads(line)
            if case["id"] in earlier_ids or case["pdf_sha256"] in hashes or case["first_page_sha256"] in first_hashes:
                exclusions.append({"id": case["id"], "reason": "prior_or_duplicate_physical_identity"})
                continue
            try:
                actual_ranges = scope_ranges(case)
            except ValueError as error:
                exclusions.append({"id": case["id"], "reason": str(error)})
                continue
            if source.digest(Path(case["pdf"])) != case["pdf_sha256"]:
                raise ValueError(f"Changed original PDF for {case['id']}")
            if source.digest(Path(case["annotation_source"])) != case["annotation_sha256"]:
                raise ValueError(f"Changed source annotation for {case['id']}")
            case["scope"]["ranges"] = actual_ranges
            earlier_ids.add(case["id"])
            hashes.add(case["pdf_sha256"])
            if case["first_page_sha256"]:
                first_hashes.add(case["first_page_sha256"])
            selected.append(case)
            if len(selected) == target:
                break
        if len(selected) == target:
            break
    if len(selected) != target:
        raise ValueError(f"Only {len(selected)} eligible candidates, need {target}; excluded {exclusions}")
    output.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in selected))
    result = {"case_count": target, "cohort_sha256": source.digest(output), "historical_identity_checks": previous_count,
              "candidate_pools": [{"path": str(path), "sha256": source.digest(path)} for path in pools],
              "source_scope_kinds": dict(Counter(row["scope_kind"] for row in selected)),
              "annotation_splits": dict(Counter(row["annotation_split"] for row in selected)),
              "candidate_pages": dict(Counter(len(row["pages"]) for row in selected)),
              "same_page_eligible_distractor_cases": sum(any(r["qualifies"] and not r["in_scope"]
                        and r["page"] in case["scope"]["pages"] for r in case["rows"]) for case in selected),
              "expected_count_range": [min(row["answer"] for row in selected), max(row["answer"] for row in selected)],
              "total_rows": sum(len(row["rows"]) for row in selected),
              "qualification_kind": dict(Counter("any_data_cell_exact" if c["predicate"].get("complete_entry_anywhere")
                                                 else "matching_field" for c in selected)),
              "pdf_row_mapping": dict(Counter(row["pdf_value_matching"] for c in selected for row in c["rows"])),
              "exclusions": exclusions, "ids": [c["id"] for c in selected]}
    receipt.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


def run(args):
    ids, hashes, first_hashes = load_previous()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    all_paths = [path for name in args.splits for path in sorted((ANNOTATIONS / name / "tables").glob("PMC*_tables.json"),
                key=lambda path: hashlib.sha256(path.name.encode()).digest()) if path.name.split("_")[0] not in ids]
    selected = []
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for start in range(0, len(all_paths), args.batch):
            paths = all_paths[start:start + args.batch]
            for result in workers.map(collect, paths, repeat(args.pdfs), repeat(args.kind), repeat(args.mode)):
                if result is None or result["id"] in ids or result["pdf_sha256"] in hashes:
                    continue
                if result["first_page_sha256"] in first_hashes:
                    continue
                selected.append(result)
                ids.add(result["id"])
                hashes.add(result["pdf_sha256"])
                if result["first_page_sha256"]:
                    first_hashes.add(result["first_page_sha256"])
                staging = args.output.with_suffix(".tmp")
                staging.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected))
                staging.replace(args.output)
                print(f"Accepted {result['id']}: {len(selected)} {args.kind} articles", flush=True)
            print(f"Screened {start + len(paths)} annotation files", flush=True)
            if len(selected) >= args.target:
                break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("table", "row_interval"), default="table")
    parser.add_argument("--mode", choices=("shared_header", "categorical"), default="shared_header")
    parser.add_argument("--output", type=Path, default=ART / "table_candidates.jsonl")
    parser.add_argument("--pdfs", type=Path, default=ART / "source_pdfs")
    parser.add_argument("--splits", nargs="+", choices=("test", "val", "train"), default=("test", "val", "train"))
    parser.add_argument("--target", type=int, default=36)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--freeze-pools", type=Path, nargs="+", help="Freeze candidate snapshots in priority order")
    args = parser.parse_args()
    if args.freeze_pools:
        freeze(args.freeze_pools, OUT / "cohort.jsonl", OUT / "cohort_receipt.json", args.target)
    else:
        run(args)


if __name__ == "__main__":
    main()
