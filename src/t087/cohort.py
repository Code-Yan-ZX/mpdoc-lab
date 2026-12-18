"""Build a document-disjoint PubTables-v2 test cohort with physically verified column roles."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from decimal import Decimal
import hashlib
from itertools import combinations
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

import pymupdf

from src.t079.cohort import PUBTABLES, digest, normalized, open_source, tokens
from src.t080.cohort import locations, part_word_index, pdf_identity
from src.t081.pair_candidates import ART, ROOT
from src.t083.sources import history, parsed_tables

OUT = ROOT / "research/results/T087"
ARCHIVE = ART / "T087/pdfs"
ANNOTATIONS = ART / "T079/corpus/pubtablesv2/Full Documents"
SPLITS = ("test", "val")
SEED = "t087-native-column-source-20261203-v1"
NUMBER = re.compile(r"([+\-−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)([%*†‡]*)")
PMCID = re.compile(r"PMC\d+", re.I)


def compact(text):
    return "".join(char for char in normalized(text) if char.isalnum() or char == "%")


def number(text):
    match = NUMBER.fullmatch(normalized(text).replace(" ", ""))
    if match is None:
        return None
    value = Decimal(match[1].replace(",", "").replace("−", "-"))
    return [str(value.normalize()), "%" in match[2]]


def display(text):
    return " ".join(text.split())


def doc_id(path):
    return path.name.partition("_")[0]


def source_key(path):
    return hashlib.sha256(f"{SEED}|{doc_id(path)}".encode()).digest()


def read_jsonl(path):
    return map(json.loads, path.read_text(encoding="utf-8").splitlines())


def read_identity(path):
    try:
        return pdf_identity(path)
    except (OSError, ValueError, RuntimeError):
        return None, None


def previous(workers):
    ids, hashes, counts = history(workers)
    prior_sources = OUT.parent
    extra_paths = []
    for task in range(75, 87):
        store = ART / f"T{task:03d}"
        if task <= 82:
            # T083 history covers the earlier canonical caches. Include experiment-specific sources too.
            folders = [path for path in store.iterdir() if path.is_dir() and "source" in path.name] if store.exists() else []
        else:
            folders = [store]
        for folder in folders:
            for path in folder.rglob("*.pdf"):
                match = PMCID.search(str(path.relative_to(store)))
                if match:
                    ids.add(match[0].upper())
                    extra_paths.append(path)
        result_path = prior_sources / f"T{task:03d}"
        files = list(result_path.glob("*.jsonl"))
        if task == 86:
            files.extend(result_path.glob("*/*.jsonl"))
        for path in files:
            if any(word in path.stem for word in ("inventory", "attempts", "requests", "predictions", "raw")):
                continue
            for row in read_jsonl(path):
                text = f"{row.get('id', '')} {row.get('pdf', '')}"
                for match in PMCID.finditer(text):
                    ids.add(match[0].upper())
                if row.get("pdf_sha256"):
                    hashes["byte"].add(row["pdf_sha256"])
                if row.get("first_page_sha256"):
                    hashes["first"].add(row["first_page_sha256"])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for binary, first in pool.map(read_identity, sorted(set(extra_paths)), chunksize=3):
            if binary:
                hashes["byte"].add(binary)
            if first:
                hashes["first"].add(first)
    counts.update(total_prior_ids=len(ids), total_prior_pdf_hashes=len(hashes["byte"]),
                  total_prior_normalized_first_page_hashes=len(hashes["first"]), extra_pdf_paths=len(set(extra_paths)))
    return ids, hashes, counts


def projection(path):
    try:
        tables = list(parsed_tables(json.loads(path.read_bytes())))
    except (OSError, ValueError, IndexError, TypeError, KeyError, ET.ParseError):
        return []
    output = []
    names = Counter(normalized(table.name) for table, _ in tables)
    for table, _ in tables:
        pages = sorted(table.pages)
        if (len(pages) not in (2, 3, 4) or len(pages) != len(table.parts)
                or pages != list(range(pages[0], pages[-1] + 1))
                or names[normalized(table.name)] != 1 or len(table.grid) > 150):
            continue
        headers = list(map(display, table.header))
        header_count = Counter(map(compact, headers))
        role_columns = {i for i, name in enumerate(headers) if 2 <= len(compact(name)) <= 60
                        and any(char.isalpha() for char in name) and header_count[compact(name)] == 1
                        and number(name) is None}
        if len(role_columns) < 2:
            continue
        counts = Counter(normalized(value) for row in table.grid for value in set(row))
        proposals = []
        for index, row in enumerate(table.grid[table.first_data:], start=table.first_data):
            values = [number(value) for value in row]
            valid_pairs = [(a, b) for a, b in combinations(sorted(role_columns), 2)
                           if b < len(values) and values[a] and values[b] and values[a] != values[b]]
            if not valid_pairs:
                continue
            for column, raw_label in enumerate(row[:3]):
                label = display(raw_label)
                if (not 2 <= len(compact(label)) <= 75 or not any(c.isalpha() for c in label)
                        or counts[normalized(raw_label)] != 1 or any(c in label for c in '"\t\n')):
                    continue
                for left, right in valid_pairs:
                    if column < left:
                        numeric_count = sum(value is not None for value in values)
                        priority = (numeric_count != 2, index, column, left, right)
                        proposals.append((priority, label, [headers[left], headers[right]], [values[left], values[right]]))
        if proposals:
            output.append((table, sorted(proposals)))
    return output


def ycenter(box):
    return (box[1] + box[3]) / 2


def merged_box(words):
    return [min(word[0] for word in words), min(word[1] for word in words),
            max(word[2] for word in words), max(word[3] for word in words)]


def page_words(pdf, part):
    page = pdf[part["page_num"]]
    return page.get_text("words", clip=pymupdf.Rect(part["pdf_bbox"]) + (-2, -2, 2, 2))


def word_lines(words):
    lines = []
    for word in sorted(words, key=lambda item: (ycenter(item), item[0])):
        if not lines or abs(ycenter(word) - ycenter(lines[-1][0])) > 3:
            lines.append([])
        lines[-1].append(word)
    return [sorted(line, key=lambda word: word[0]) for line in lines]


def header_witness(words, role):
    """Return source boxes for exact consecutive tokens, permitting wrapped titles."""
    target = compact(role)
    found = set()
    prefixes = []
    for line in word_lines(words):
        current = []
        for start, word in enumerate(line):
            text = ""
            for i in range(start, len(line)):
                if i > start and line[i][0] - line[i - 1][2] > 16:
                    break
                text += compact(line[i][4])
                if not text:
                    continue
                box = merged_box(line[start:i + 1])
                if text == target:
                    found.add(tuple(box))
                if target.startswith(text) and text != target:
                    current.append((text, box))
                for prefix, prev in prefixes:
                    if not 1 < box[1] - prev[1] <= 24 or box[0] > prev[2] + 3 or prev[0] > box[2] + 3:
                        continue
                    joined = prefix + text
                    combined = merged_box([prev, box])
                    if joined == target:
                        found.add(tuple(combined))
                    elif target.startswith(joined):
                        current.append((joined, combined))
        prefixes.extend(current)
    if len(found) == 1:
        return list(next(iter(found)))
    # Superscript or blank PDF tokens can yield several nearly identical envelopes.
    if found and all(max(box[i] for box in found) - min(box[i] for box in found) <= 3 for i in range(4)):
        return list(min(found, key=lambda box: (box[2] - box[0]) * (box[3] - box[1])))
    return None


def physical_header(words, part, role, before):
    top = part["pdf_bbox"][1]
    upper_words = [word for word in words if top - 2 <= word[1] < min(top + 65, before) and word[3] <= before]
    box = header_witness(upper_words, role)
    return ({"page": part["page_num"] + 1, "box": box} if box else None), upper_words


def ground_table(pdf, table, proposals):
    parts = sorted(table.parts, key=lambda part: part["page_num"])
    if any(part["page_num"] >= len(pdf) or pdf[part["page_num"]].rotation for part in parts):
        return None
    source_index = part_word_index(pdf, table)
    first = parts[0]
    observations = {part["page_num"]: page_words(pdf, part) for part in parts}
    label_cache, header_cache, local_cache = {}, {}, {}
    for priority, label, roles, expected in proposals:
        if label not in label_cache:
            hits = locations(source_index, tokens(label))
            label_cache[label] = hits[0] if len(hits) == 1 else None
        occurrence = label_cache[label]
        if occurrence is None:
            continue
        target, _, _, label_box, _ = occurrence
        target_number = target["page_num"]
        if target_number <= first["page_num"] or label_box.height > 16:
            continue
        row_words = [word for word in observations[target_number] if abs(ycenter(word) - ycenter(label_box)) <= 4]
        row_numbers = [word for word in row_words if number(word[4]) is not None]
        value_hits = [[word for word in row_numbers if number(word[4]) == value] for value in expected]
        if any(len(hits) != 1 for hits in value_hits):
            continue
        words = [hits[0] for hits in value_hits]
        if not label_box.x1 + 1 < words[0][0] < words[1][0]:
            continue
        headers = []
        for role in roles:
            if role not in header_cache:
                header_cache[role] = physical_header(observations[first["page_num"]], first, role, float("inf"))[0]
            headers.append(header_cache[role])
        if any(header is None for header in headers) or headers[0]["box"][2] > headers[1]["box"][0] + 1:
            continue
        local = []
        uncertain = False
        for role in roles:
            cache_key = (target_number, role, label_box.y0)
            if cache_key not in local_cache:
                local_cache[cache_key] = physical_header(observations[target_number], target, role, label_box.y0 - 1)
            local_header, upper_words = local_cache[cache_key]
            local.append(local_header)
            if local_header is None:
                # Leave out partially matched/wrapped titles whose actual repetition is ambiguous.
                appeared = " ".join(word[4] for word in upper_words)
                role_tokens = [compact(word) for word in role.split() if len(compact(word)) >= 3]
                available = {compact(word) for word in appeared.split()}
                uncertain |= bool(role_tokens) and all(word in available for word in role_tokens)
                # Also detect a full source title outside the pre-target/65-point header window.
                uncertain |= header_witness(observations[target_number], role) is not None
        if uncertain:
            continue
        witnesses = [{"value": val, "page": target_number + 1, "box": list(word[:4]), "text": word[4]}
                     for val, word in zip(expected, words)]
        gold = {"stratum": "repeated_header" if all(local) else "missing_header", "expected": witnesses,
                "source_headers": headers, "target_headers": local, "values": [word[4] for word in words],
                "parts": [{"page": part["page_num"] + 1, "bbox": part["pdf_bbox"]} for part in parts],
                "row": {"page": target_number + 1, "bbox": merged_box(row_words), "label_bbox": list(label_box)},
                "published_row_one_based": priority[1] + 1, "columns_zero_based": list(priority[-2:]),
                "row_numeric_word_count": len(row_numbers), "row_annotated_numeric_cell_count": sum(number(v) is not None for v in table.grid[priority[1]])}
        # Private reader-boundary clips use the row-label band, target-header witnesses, and original part bounds.
        return {"table": table.name, "row_label": label, "roles": roles}, gold
    return None


def check_candidate(path, projected):
    identity = doc_id(path)
    pdf_path, original_url = open_source(identity, ARCHIVE)
    if pdf_path is None:
        return {"id": identity, "status": "original_unavailable", "source_url": original_url}
    try:
        with pymupdf.open(pdf_path) as pdf:
            for table, proposals in projected:
                result = ground_table(pdf, table, proposals)
                if result:
                    pub, gold = result
                    pdf_hash, page_hash = pdf_identity(pdf_path)
                    return {"id": identity, "status": "admitted", "source_url": original_url,
                            "public": {"id": identity, "pdf": str(pdf_path), "pdf_sha256": pdf_hash} | pub,
                            "gold": {"id": identity, "first_page_sha256": page_hash,
                                     "annotation_path": str(path), "annotation_split": path.parent.parent.name,
                                     "annotation_sha256": digest(path),
                                     "source_url": original_url} | gold}
    except (OSError, RuntimeError, ValueError, IndexError, TypeError) as exc:
        return {"id": identity, "status": "source_error", "detail": str(exc), "source_url": original_url}
    return {"id": identity, "status": "original_has_no_verified_pair", "source_url": original_url}


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--per-stratum", type=int, default=12)
    parser.add_argument("--max-sources", type=int, default=220)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    start = time.perf_counter()
    ids, hashes, history_meta = previous(args.workers)
    all_paths = [path for split in SPLITS for path in sorted(
        (ANNOTATIONS / split / "tables").glob("PMC*_tables.json"), key=source_key
    )]
    candidates = [path for path in all_paths if doc_id(path) not in ids]
    print(f"Archive test/validation annotations: {len(all_paths)}. Previously used IDs: {len(ids)}. Unused IDs: {len(candidates)}.", flush=True)
    status = Counter()
    strata = Counter()
    public, references, journal, overflow = [], [], [], []
    for start_index in range(0, len(candidates), args.batch):
        paths = candidates[start_index:start_index + args.batch]
        qualified = []
        for path in paths:
            projected = projection(path)
            if projected:
                qualified.append((path, projected))
            else:
                status["annotation_ineligible"] += 1
        allowed = args.max_sources - sum(v for k, v in status.items() if k != "annotation_ineligible")
        if allowed <= 0:
            break
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            submitted = qualified[:allowed]
            originals = pool.map(check_candidate, (item[0] for item in submitted), (item[1] for item in submitted))
            for record, (submitted_path, _) in zip(originals, submitted, strict=True):
                record["annotation_split"] = submitted_path.parent.parent.name
                if record["status"] == "admitted":
                    pub, gold = record.pop("public"), record.pop("gold")
                    if pub["pdf_sha256"] in hashes["byte"] or gold["first_page_sha256"] in hashes["first"]:
                        record["status"] = "historical_or_cohort_pdf_duplicate"
                    else:
                        record["stratum"] = gold["stratum"]
                        hashes["byte"].add(pub["pdf_sha256"])
                        if gold["first_page_sha256"]:
                            hashes["first"].add(gold["first_page_sha256"])
                        if strata[gold["stratum"]] < args.per_stratum:
                            strata[gold["stratum"]] += 1
                            public.append(pub)
                            references.append(gold)
                        else:
                            record["status"] = "within_stratum_quota_filled"
                            overflow.append({"public": pub, "gold": gold})
                journal.append(record)
                status[record["status"]] += 1
        print(f"Verified {len(journal)} physical originals or source attempts, strata {dict(strata)}.", flush=True)
        if len(public) == 2 * args.per_stratum:
            break
    if len(public) != 2 * args.per_stratum:
        # Preserve distinct available originals and the exact stratum count when the archive cannot fill a quota.
        for record in overflow[:2 * args.per_stratum - len(public)]:
            public.append(record["public"])
            references.append(record["gold"])
            strata[record["gold"]["stratum"]] += 1
    OUT.mkdir(parents=True, exist_ok=True)
    files = {"public": OUT / "cohort_input.jsonl", "gold": OUT / "cohort_reference.jsonl",
             "screening": OUT / "cohort_sources.jsonl"}
    for key, rows in (("public", public), ("gold", references), ("screening", journal)):
        write_jsonl(files[key], rows)
    receipt = {"annotation_dataset": PUBTABLES, "annotation_splits_in_precedence_order": list(SPLITS), "source_seed": SEED,
               "source_selection": "first verified unique PDF per stratum in seeded source order (test before validation), with a preference per PDF for an annotation row with exactly two numeric cells",
               "history": history_meta, "all_annotations": len(all_paths), "unused_ids": len(candidates),
               "screening": status, "strata": strata, "source_attempt_limit": args.max_sources,
               "selected_by_split": Counter(row["annotation_split"] for row in references),
               "files_sha256": {str(path): digest(path) for path in files.values()},
               "runner_sha256": digest(Path(__file__)), "elapsed_seconds": time.perf_counter() - start}
    (OUT / "cohort_receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
