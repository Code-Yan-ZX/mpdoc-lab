"""Prepare an annotation-only manifest of matched, within-document continuation windows.

Use PubTables-v2 test documents and screen out known T079/T080 cached and formal
PMCID values. A terminal negative compares the last slot on the left page to the
first slot on the right, with the same column count and a shared non-generic
header. Prefer identical nonempty header sets. Keep one official positive and
one terminal negative per PDF, and record an additional different-table right
slot when visible on the positive page. Prefer distinct windows. Development
and holdout are disjoint by PMCID. Original-PDF and journal checks are pending.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata


ROOT = Path(__file__).resolve().parents[2]
ART = ROOT.parent / "artifacts"
T079_CACHE = ART / "T079/corpus/pubtablesv2"
TEST = T079_CACHE / "Full Documents/test"
SEED = "t081-b-pair-preaudit-v1"
GENERIC_HEADERS = {
    "", "-", "%", "(%)", "n", "(n)", "no", "no.", "number", "count", "id", "p", "p value", "p-value",
    "col", "column", "row", "index", "total", "title", "label",
}


@dataclass(frozen=True)
class Slot:
    page: int
    index: int
    logical_table_index: int
    bbox: tuple
    columns: int
    headers: tuple

    @property
    def id(self):
        return f"P{self.page:03d}S{self.index:02d}"

    def record(self):
        return {"id": self.id} | asdict(self)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def normalized(label):
    return " ".join(unicodedata.normalize("NFKC", label).casefold().split())


def seeded_key(label):
    return hashlib.sha256(f"{SEED}|{label}".encode()).hexdigest()


def prior_pmcids():
    folders = [T079_CACHE / "pdfs", ART / "T080/source_pdfs", ART / "T080/source_pdfs_categorical"]
    ids = {file.stem for folder in folders for file in folder.glob("PMC*.pdf")}
    for run in ("T079", "T080"):
        path = ROOT / "research/results" / run / "cohort.jsonl"
        ids.update(json.loads(line)["id"] for line in path.read_text().splitlines() if line.strip())
    return ids


def read_slots(raw_tables):
    pages = defaultdict(list)
    seen = set()
    for ti, table in enumerate(raw_tables):
        columns = len(table["grid_con"][0]) if table["grid_con"] else 0
        headers = {normalized(cell["xml_text_content"]) for cell in table["cells"] if cell["is_column_header"]}
        headers = tuple(sorted(token for token in headers - GENERIC_HEADERS if any(c.isalpha() for c in token)))
        for part in table["parts"]:
            page, index = part["page_num"] + 1, part["page_object_num"]
            bounds = tuple(part["pdf_bbox"])
            if (page, index) in seen or len(bounds) != 4 or not all(math.isfinite(value) for value in bounds):
                return None
            if bounds[0] >= bounds[2] or bounds[1] >= bounds[3]:
                return None
            seen.add((page, index))
            pages[page].append(Slot(page, index, ti, bounds, columns, headers))
    return {page: sorted(slots, key=lambda slot: slot.index) for page, slots in pages.items()}


def shared_headers(left, right):
    return tuple(sorted(set(left.headers) & set(right.headers)))


def rank_terminal(window):
    anchor, neighbor, overlap = window
    exact = anchor.headers == neighbor.headers
    fraction = len(overlap) / len(set(anchor.headers) | set(neighbor.headers))
    return not exact, -fraction, -len(overlap), anchor.page, anchor.index


def alternate_for(anchor, gold, candidates):
    alternatives = [slot for slot in candidates if slot.logical_table_index != gold.logical_table_index]
    return min(alternatives, default=None, key=lambda right: (
        right.columns != anchor.columns, -len(shared_headers(anchor, right)), abs(right.index - gold.index), right.index,
    ))


def read_document(pmcid, tables_path, pairs_path):
    pages = read_slots(json.loads(tables_path.read_text()))
    if not pages:
        return None
    positives, terminals = [], []
    for pair in json.loads(pairs_path.read_text()):
        left, right = [int(pair[key].rsplit("_", 1)[1]) + 1 for key in ("page_A", "page_B")]
        if right != left + 1 or left not in pages or right not in pages or pair["label"] not in (0, 1):
            return None
        anchor = pages[left][-1]
        continuations = [slot for slot in pages[right] if slot.logical_table_index == anchor.logical_table_index]
        if bool(continuations) != bool(pair["label"]):
            return None
        if continuations:
            gold = continuations[0]
            positives.append((anchor, gold, alternate_for(anchor, gold, pages[right])))
        else:
            neighbor = pages[right][0]
            overlap = shared_headers(anchor, neighbor)
            if anchor.columns == neighbor.columns and overlap:
                terminals.append((anchor, neighbor, overlap))
    if not positives or not terminals:
        return None

    terminal_anchor, first_right, overlap = min(terminals, key=rank_terminal)
    terminal_pages = {terminal_anchor.page, first_right.page}
    left, gold, alternate = min(positives, key=lambda pair: (
        len({pair[0].page, pair[1].page} & terminal_pages), pair[2] is None,
        abs(pair[0].page - terminal_anchor.page), pair[0].page,
    ))
    return {
        "id": pmcid,
        "record_type": "annotation_candidate_unverified_original_pdf",
        "official_split": "test",
        "original_pdf_verified": False,
        "journal_id": None,
        "sources": {
            "logical_table_parts": {"path": str(tables_path), "sha256": digest(tables_path)},
            "official_page_pair_labels": {"path": str(pairs_path), "sha256": digest(pairs_path)},
        },
        "positive": {
            "pages": [left.page, gold.page], "official_label": 1,
            "anchor": left.record(), "candidate": gold.record(), "gold_target_slot_id": gold.id,
            "alternate_wrong_slot": alternate.record() if alternate else None,
        },
        "hard_terminal_negative": {
            "pages": [terminal_anchor.page, first_right.page], "official_label": 0,
            "anchor": terminal_anchor.record(), "candidate": first_right.record(), "gold_target_slot_id": None,
            "shared_headers": overlap,
            "header_match": "exact" if terminal_anchor.headers == first_right.headers else "partial",
        },
    }


def assign_splits(records, development, holdout):
    strata = defaultdict(list)
    for row in records:
        strata[row["hard_terminal_negative"]["header_match"]].append(row)
    for group in strata.values():
        group.sort(key=lambda row: seeded_key(row["id"]))
    available = min(development + holdout, len(records))
    if available <= development:
        raise ValueError(f"Only {available} candidate PDFs are available for both splits")
    exact = strata["exact"][:available]
    partial = strata["partial"][:available - len(exact)]
    exact_dev = round(development * len(exact) / available)
    exact_dev = max(development - len(partial), min(len(exact), exact_dev))
    dev = exact[:exact_dev] + partial[:development - exact_dev]
    test = exact[exact_dev:] + partial[development - exact_dev:]
    return ([dict(row, split="development") for row in sorted(dev, key=lambda r: seeded_key(r["id"]))]
            + [dict(row, split="holdout") for row in sorted(test, key=lambda r: seeded_key(r["id"]))])


def build(output, development, holdout):
    previous = prior_pmcids()
    records = []
    for pairs in sorted((TEST / "cross_page_table_pairs").glob("PMC*.json")):
        pmcid = pairs.stem
        if pmcid in previous:
            continue
        tables = TEST / "tables" / f"{pmcid}_tables.json"
        record = read_document(pmcid, tables, pairs)
        if record is not None:
            records.append(record)
    result = assign_splits(records, development, holdout)
    output.parent.mkdir(parents=True, exist_ok=True)
    staged = output.with_suffix(".tmp")
    staged.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in result))
    staged.replace(output)
    print(json.dumps({
        "eligible_pmcids": len(records), "prior_exclusion_ids": len(previous), "candidate_pmcids": len(result),
        "splits": Counter(row["split"] for row in result),
        "split_header_strata": {split: Counter(row["hard_terminal_negative"]["header_match"] for row in result
                                               if row["split"] == split) for split in ("development", "holdout")},
        "alternate_wrong_slot_pmcids": sum(row["positive"]["alternate_wrong_slot"] is not None for row in result),
        "manifest_sha256": digest(output),
    }, sort_keys=True), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "research/results/T081/pair_candidates.jsonl")
    parser.add_argument("--development", type=int, default=12)
    parser.add_argument("--holdout", type=int, default=36)
    args = parser.parse_args()
    if args.development <= 0 or args.holdout <= 0:
        parser.error("Both split sizes must be positive")
    build(args.output, args.development, args.holdout)


if __name__ == "__main__":
    main()
