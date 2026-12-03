"""Build a source-annotated counting cohort from original PMC article PDFs."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from decimal import Decimal
import hashlib
from itertools import repeat
import json
from pathlib import Path
import re
import unicodedata
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET

import pymupdf

from src.t079 import interval


PMC = "https://pmc-oa-opendata.s3.amazonaws.com"
PUBTABLES = "https://huggingface.co/datasets/kensho/PubTables-v2"
NUMBER = re.compile(r"^([−–+-]?\d+(?:[.,]\d+)?)(\s*%?)$")
WORD = re.compile(r"\w+|[%+−–.-]", re.UNICODE)
IDENTIFIER_COLUMN = re.compile(
    r"^(?:index|number|no|nr|id|pmid|pubmed\s*id|doi|reference|ref|"
    r"(?:s|sr|serial|row|record|study|article|item|participant|patient|case|experiment|figure|table)\s*[ #._/-]*\s*"
    r"(?:no|number|id|index))\.?$", re.I,
)


def normalized(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def tokens(value):
    return WORD.findall(normalized(value))


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


@dataclass
class Table:
    name: str
    grid: list
    parts: list
    cells: list
    first_data: int

    @property
    def pages(self):
        return {part["page_num"] + 1 for part in self.parts}

    @property
    def header(self):
        return self.grid[self.first_data - 1]

    @classmethod
    def read(cls, raw):
        label = re.search(r"<label>([^<]+)</label>", raw["original_markup"])
        if not label or not raw["grid_con"]:
            return None
        try:
            name = " ".join(ET.fromstring(label[0]).text.split())
        except ET.ParseError:
            return None
        if not re.fullmatch(r"Table\s+\d+[A-Za-z]?", name, re.I):
            return None
        headers = {max(c["row_nums"]) for c in raw["cells"] if c["is_column_header"] and c["row_nums"]}
        first = 0
        while first in headers:
            first += 1
        if not first:
            first = 1
        if len(raw["grid_con"]) - first < 3:
            return None
        return cls(name, raw["grid_con"], raw["parts"], raw["cells"], first)


def matching_count(values, predicate):
    return sum(predicate(value) for value in values)


def numerical(value):
    match = NUMBER.fullmatch(value.strip())
    if not match:
        return None
    raw = match[1].replace("−", "-").replace("–", "-")
    if "," in raw:
        if re.fullmatch(r"[+-]?\d{1,3},\d{3}", raw):
            raw = raw.replace(",", "")
        else:
            return None
    return Decimal(raw), match[2].strip()


def predicates(inside, outside):
    examples = Counter(normalized(v) for v in inside)
    for value, count in sorted(examples.items(), key=lambda item: (-item[1], item[0])):
        if not 2 <= count <= len(inside) - 2 or len(value) > 24 or not value or numerical(value):
            continue
        display = next(v for v in inside if normalized(v) == value)
        if display.strip().lower() in {"n/a", "nr", "na", "not reported", "unknown", "missing", "-", "–"}:
            continue
        def predicate(cell, criterion=value):
            return normalized(cell) == criterion
        if 1 <= matching_count(outside, predicate) < len(outside):
            yield f'is exactly "{display.strip()}"', predicate, 0

    inside_numbers = [numerical(v) for v in inside]
    outside_numbers = [numerical(v) for v in outside]
    if not all(inside_numbers) or not all(outside_numbers):
        return
    all_numbers = inside_numbers + outside_numbers
    units = {unit for _, unit in all_numbers}
    if len(units) != 1:
        return
    for threshold in sorted({number for number, _ in inside_numbers}):
        def predicate(cell, point=threshold):
            return numerical(cell)[0] >= point
        icount = matching_count(inside, predicate)
        ocount = matching_count(outside, predicate)
        if 2 <= icount <= len(inside) - 2 and 1 <= ocount < len(outside):
            yield f"is at least {threshold}{next(iter(units))}", predicate, abs(len(inside) - 2 * icount)


def candidate_pages(first, last):
    if last - first >= 6:
        return None
    return list(range(first, last + 1))


def proposes(tables):
    proposals = []
    for target in tables:
        if not 2 <= len(target.pages) <= 4:
            continue
        data_rows = list(range(target.first_data, len(target.grid)))
        for other in tables:
            if target is other or len(other.pages) > 2:
                continue
            pages = candidate_pages(min(target.pages | other.pages), max(target.pages | other.pages))
            if pages is None or min(abs(p - q) for p in target.pages for q in other.pages) > 1:
                continue
            if not 5 <= len(data_rows) <= 38 or not 2 <= len(other.grid) - other.first_data <= 29:
                continue
            other_rows = list(range(other.first_data, len(other.grid)))
            for column, header in enumerate(target.header):
                if not header.strip() or len(header) > 55 or target.header.count(header) != 1:
                    continue
                matching = [i for i, h in enumerate(other.header) if normalized(h) == normalized(header)]
                if len(matching) != 1:
                    continue
                other_column = matching[0]
                candidates = [([idx for idx in data_rows], target, column, True), (other_rows, other, other_column, False)]
                proposals.extend(make_proposals(target, candidates, header.strip(), pages, None))

        for cell in target.cells:
            group = " ".join(cell["xml_text_content"].split())
            rows = cell["row_nums"]
            group_column = cell["column_nums"]
            if (not 5 <= len(rows) <= 32 or not group or len(group) > 55 or len(group_column) != 1
                    or rows[0] < target.first_data or group_column[0] > 1):
                continue
            if rows != list(range(rows[0], rows[-1] + 1)):
                continue
            span = range(target.first_data, len(target.grid))
            outside = sorted(set(span) - set(rows))
            if not 3 <= len(outside) <= 32:
                continue
            pages = candidate_pages(min(target.pages), max(target.pages))
            for column, header in enumerate(target.header):
                if column in group_column or not header.strip() or len(header) > 55 or target.header.count(header) != 1:
                    continue
                candidates = [(rows, target, column, True), (outside, target, column, False)]
                group_name = target.header[group_column[0]].strip()
                proposals.extend(make_proposals(target, candidates, header.strip(), pages, (group_name, group)))
    return sorted(proposals, key=lambda item: item[0])


def make_proposals(target, candidates, header, pages, group):
    if pages is None:
        return []
    values = [[table.grid[row][column] for row in indices] for indices, table, column, _ in candidates]
    if not all(values[0]) or not all(values[1]):
        return []
    output = []
    for phrase, predicate, imbalance in predicates(*values):
        size = sum(len(items) for items in values)
        rank = (group is None, abs(22 - size), imbalance, target.name, normalized(header), phrase)
        output.append((rank, target, candidates, header, pages, group, phrase, predicate))
    return output


def box_tokens(page, box):
    expanded = pymupdf.Rect(box.x0 - 1, box.y0 - 1, box.x1 + 1, box.y1 + 1)
    return tokens(page.get_textbox(expanded))


def located_text(page, region, label):
    expected = tokens(label)
    boxes = page.search_for(label, clip=region)
    matches = []
    for start, box in enumerate(boxes):
        matched = box_tokens(page, box)
        if not matched or matched != expected[:len(matched)]:
            continue
        whole = pymupdf.Rect(box)
        previous = box
        for extra in boxes[start + 1:]:
            if matched == expected or not 0 < extra.y0 - previous.y0 < 24:
                break
            if extra.x1 <= box.x0 - 3 or extra.x0 >= box.x1 + 12:
                break
            matched = matched + box_tokens(page, extra)
            if matched != expected[:len(matched)]:
                break
            whole |= extra
            previous = extra
        if matched == expected:
            matches.append(whole)
    return matches


def includes_tokens(haystack, needle):
    return bool(needle) and any(haystack[i:i + len(needle)] == needle for i in range(len(haystack)))


def mapping_for(pdf, table, row, column, part_text):
    value = table.grid[row][column]
    possible = []
    for idx, label in enumerate(table.grid[row]):
        if idx == column or not 3 <= len(label) <= 105 or not any(c.isalnum() for c in label):
            continue
        key = normalized(label)
        if sum(any(normalized(cell) == key for cell in other) for other in table.grid) != 1:
            continue
        if not tokens(label):
            continue
        possible.append((not any(c.isalpha() for c in label), idx, len(label), label))

    for _, _, _, label in sorted(possible):
        found = []
        for part in table.parts:
            page = pdf[part["page_num"]]
            region = pymupdf.Rect(part["pdf_bbox"])
            for box in located_text(page, region, label):
                found.append((part, page, region, box))
        if len(found) != 1:
            continue
        part, page, region, box = found[0]
        band = pymupdf.Rect(region.x0 - 1, box.y0 - 6, region.x1 + 1, box.y1 + 6) & page.rect
        search = tokens(page.get_textbox(band))
        needle = tokens(value)
        match_mode = "row_band"
        if not includes_tokens(search, needle):
            match_mode = "table_part"
            key = (table.name, part["page_num"], part["page_object_num"])
            if not includes_tokens(part_text[key], needle):
                match_mode = "merged_cell_other_part"
                merged = any(row in item["row_nums"] and column in item["column_nums"] and len(item["row_nums"]) > 1
                             for item in table.cells)
                if not merged or not any(includes_tokens(chunk, needle) for key, chunk in part_text.items()
                                            if key[0] == table.name):
                    continue
        label = " ".join(label.split())
        return {"page": part["page_num"] + 1, "label": label, "value": " ".join(value.split()),
                "table": table.name, "bbox": list(box),
                "y_fraction": round((box.y0 + box.y1) / (2 * page.rect.height), 4),
                "published_row": row + 1, "source_anchor": label, "pdf_value_matching": match_mode}
    return None


def open_source(pmcid, output):
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{pmcid}.pdf"
    url = f"{PMC}/{pmcid}.1/{pmcid}.1.pdf"
    if not path.exists():
        try:
            with urllib.request.urlopen(url, timeout=12) as response:
                data = response.read()
        except (urllib.error.URLError, TimeoutError):
            return None, url
        if not data.startswith(b"%PDF-"):
            return None, url
        staging = path.with_suffix(".tmp")
        staging.write_bytes(data)
        staging.replace(path)
    return path, url


def collect_table(pdf, source, proposal, maps, part_text):
    _, target, candidates, header, pages, group, criterion, predicate = proposal
    if max(pages) > len(pdf):
        return None
    records = []
    for indices, table, column, in_scope in candidates:
        for row in indices:
            key = (table.name, row, column)
            if key not in maps:
                maps[key] = mapping_for(pdf, table, row, column, part_text)
            if maps[key] is None:
                return None
            rec = dict(maps[key], in_scope=in_scope, qualifies=predicate(table.grid[row][column]))
            rec["id"] = rec["label"]
            records.append(rec)

    records.sort(key=lambda rec: (rec["page"], rec["y_fraction"], rec["id"]))
    if len({normalized(row["id"]) for row in records}) != len(records):
        return None
    scope_rows = [row for row in records if row["in_scope"]]
    scope_pages = sorted({row["page"] for row in scope_rows})
    answer_pages = {row["page"] for row in scope_rows if row["qualifies"]}
    if len(scope_pages) < 2 or len(answer_pages) < 2:
        return None

    if group is None:
        scope_target = target.name
        scope_description = f"Use {target.name} and its continuation only."
    else:
        group_name, group_label = group
        scope_target = f'the "{group_label}" group of {target.name}'
        scope_description = f'Use only the "{group_label}" group of {target.name}'
        if group_name:
            scope_description += f' as indicated by the "{group_name}" column'
        scope_description += "."

    part_notes = []
    for page in scope_pages:
        scope_region = [row for row in scope_rows if row["page"] == page]
        first = round(min(r["y_fraction"] for r in scope_region) * 100)
        last = round(max(r["y_fraction"] for r in scope_region) * 100)
        part_notes.append(f"physical page {page}, from roughly {first}% to {last}% down the page")
    scope_description += " The in-scope row centers run as follows: " + "; ".join(part_notes) + "."
    question = f'How many data rows in {scope_target} have an entry that {criterion} in the "{header}" column?'
    return {"question": question, "scope": {"pages": scope_pages, "description": scope_description},
            "pages": pages, "rows": records, "answer": sum(row["qualifies"] for row in scope_rows),
            "annotation_source": str(source), "annotation_sha256": digest(source),
            "table": target.name, "predicate": {"column": header, "criterion": criterion},
            "scope_kind": "table" if group is None else "group"}


def collect_document(source, pdf_dir):
    pmcid = source.name.split("_")[0]
    raw = json.loads(source.read_text())
    tables = [parsed for item in raw if (parsed := Table.read(item)) is not None]
    proposals = proposes(tables)
    interval_proposals = list(interval.proposals(tables, make_proposals))
    if not proposals and not interval_proposals:
        return None
    path, url = open_source(pmcid, pdf_dir)
    if path is None:
        return None
    try:
        with pymupdf.open(path) as pdf:
            maps = {}
            if any(max(table.pages, default=0) > len(pdf) for table in tables):
                return None
            part_text = {(table.name, part["page_num"], part["page_object_num"]):
                         tokens(pdf[part["page_num"]].get_textbox(pymupdf.Rect(part["pdf_bbox"])))
                         for table in tables for part in table.parts}
            candidates = [(False, prop) for prop in proposals] + [(True, p) for p in interval_proposals]
            for is_interval, proposal in candidates:
                rec = collect_table(pdf, source, proposal, maps, part_text)
                if rec is not None:
                    if is_interval:
                        rec = interval.annotate(rec)
                        if rec is None:
                            continue
                    rec.update(id=pmcid, pdf=str(path), pdf_sha256=digest(path), source_url=url,
                               publisher_archive=f"https://pmc.ncbi.nlm.nih.gov/articles/{pmcid}/",
                               annotation_dataset=PUBTABLES,
                               annotation_split=source.parent.parent.name,
                               document_title=(pdf.metadata.get("title") or "").strip(),
                               total_pdf_pages=len(pdf))
                    return rec
    except (ValueError, RuntimeError, IndexError):
        return None
    return None


def build(args):
    excluded = set(args.exclude.read_text().split()) if args.exclude else set()
    sources = [path for directory in args.tables for path in sorted(
        directory.glob("PMC*_tables.json"), key=lambda p: hashlib.sha256(p.name.encode()).digest())]
    sources = [p for p in sources if p.name.split("_")[0] not in excluded]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    selected = []
    checked = 0
    with ProcessPoolExecutor(max_workers=args.download_workers) as pool:
        for start in range(0, len(sources), args.batch):
            batch = sources[start:start + args.batch]
            results = pool.map(collect_document, batch, repeat(args.pdf_dir))
            for result in results:
                checked += 1
                if result and result["pdf_sha256"] not in excluded:
                    selected.append(result)
                    excluded.add(result["pdf_sha256"])
            print(f"Checked {checked} annotated PDFs, selected {len(selected)}", flush=True)
            # Save batch discoveries in canonical order so auditors can start on completed cases.
            temporary = args.output.with_suffix(".tmp")
            temporary.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in selected))
            temporary.replace(args.output)
            if len(selected) >= args.target:
                break
    return len(selected)


def freeze(pools, historical_index, output, receipt, target=32, review_exclusions=None):
    """Freeze the first valid distinct articles from predeclared source-ordered pools."""
    if output.exists() or receipt.exists():
        raise FileExistsError("The frozen cohort already exists")
    history = [json.loads(line) for line in historical_index.read_text().splitlines() if line.strip()]
    seen_hashes = {row["sha256"] for row in history}
    seen_first_pages = {row["firstpage_sha256"] for row in history if row.get("firstpage_sha256")}
    review_exclusions = review_exclusions or {}
    selected, included, excluded = [], set(), []
    for annotation_mode, pool in pools:
        for line in pool.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            case_id = rec["id"]
            if case_id in included:
                continue
            if (annotation_mode, case_id) in review_exclusions:
                excluded.append({"id": case_id, "reason": review_exclusions[(annotation_mode, case_id)]})
                continue
            column = rec["predicate"]["column"].strip()
            if IDENTIFIER_COLUMN.fullmatch(column):
                excluded.append({"id": case_id, "reason": "identifier_predicate", "column": column})
                continue
            if rec["pdf_sha256"] in seen_hashes:
                excluded.append({"id": case_id, "reason": "pdf_hash_overlap"})
                continue
            labels = [normalized(row["id"]) for row in rec["rows"]]
            if len(set(labels)) != len(labels):
                excluded.append({"id": case_id, "reason": "ambiguous_printed_row_identity"})
                continue
            visible = [row for row in rec["rows"] if row["page"] in rec["pages"]]
            cells = {(row["in_scope"], row["qualifies"]) for row in visible}
            answer_pages = {row["page"] for row in visible if row["in_scope"] and row["qualifies"]}
            if len(cells) != 4 or len(answer_pages) < 2:
                excluded.append({"id": case_id, "reason": "insufficient_visible_scope_eligibility_contrast"})
                continue
            with pymupdf.open(rec["pdf"]) as document:
                from src.t079.study import validate_case
                validate_case(rec, document)
                text = re.sub(r"[^\w]", "", document[0].get_text(sort=True).casefold())
            first_page = hashlib.sha256(text.encode()).hexdigest() if len(text) >= 100 else None
            if first_page in seen_first_pages:
                excluded.append({"id": case_id, "reason": "first_page_content_overlap"})
                continue
            if digest(Path(rec["pdf"])) != rec["pdf_sha256"]:
                raise ValueError(f"Original PDF changed for {case_id}")
            included.add(case_id)
            seen_hashes.add(rec["pdf_sha256"])
            if first_page:
                seen_first_pages.add(first_page)
            rec["annotation_mode"] = annotation_mode
            rec["first_page_sha256"] = first_page
            selected.append(rec)
            if len(selected) >= target:
                break
        if len(selected) >= target:
            break
    if len(selected) != target:
        return {"eligible": len(selected), "excluded": excluded, "target": target}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in selected))
    details = {
        "eligible": len(selected), "excluded": excluded, "target": target,
        "cohort_sha256": digest(output), "historical_index": str(historical_index),
        "historical_index_sha256": digest(historical_index), "historical_pdf_count": len(history),
        "sources": [{"annotation_mode": name, "path": str(path), "sha256": digest(path)} for name, path in pools],
        "annotation_modes": Counter(row["annotation_mode"] for row in selected),
        "scope_kinds": Counter(row["scope_kind"] for row in selected),
        "page_counts": Counter(len(row["pages"]) for row in selected),
        "ids": [row["id"] for row in selected],
    }
    receipt.write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n")
    return details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, action="append", required=True)
    parser.add_argument("--pdf-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target", type=int, default=40)
    parser.add_argument("--batch", type=int, default=45)
    parser.add_argument("--download-workers", type=int, default=12)
    parser.add_argument("--exclude", type=Path)
    count = build(parser.parse_args())
    print(f"Finished with {count} candidate documents")


if __name__ == "__main__":
    main()
