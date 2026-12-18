"""Freeze native continuation lookups in official FRASER BLS release PDFs."""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
import urllib.request

import pymupdf

from src.t079.cohort import digest
from src.t080.cohort import pdf_identity
from src.t081.pair_rules import page_lines
from src.t087.cohort import compact, number
from src.t089 import cohort as historical
from src.t090.transfer_scope import ART, OUT, save

FILES = ART / "T090/transfer/bls"
MANIFESTS = OUT / "transfer_bls"
ARCHIVE = "https://fraser.stlouisfed.org/files/docs/publications/bls/newsreleases"
CANDIDATES = {
    "cpi": ("20160316", "20160616", "20170118", "20241010", "20250115", "20250212", "20250911", "20251024", "20260113"),
    "ppi": ("20250213", "20260414", "20260910"),
}
CPI_ROLES = ("Relative importance", "Unadjusted percent change")


def get_original(candidate):
    family, release = candidate
    path = FILES / f"{family}_{release}.pdf"
    url = f"{ARCHIVE}/{family}/{path.name}"
    if not path.is_file():
        with urllib.request.urlopen(url, timeout=12) as response:
            content = response.read(7 * 1024 * 1024 + 1)
        if not content.startswith(b"%PDF-") or len(content) > 7 * 1024 * 1024:
            raise ValueError(f"Unexpected official source response for {family}_{release}")
        path.write_bytes(content)
    return path, url


def y(box):
    return (box[1] + box[3]) / 2


def union(boxes):
    return [min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes)]


def printed_fragments(pdf, table):
    expected = re.compile(rf"^Table {table}\.", re.I)
    matches = []
    for physical, page in enumerate(pdf, 1):
        lines = page_lines(page)
        found = [index for index, item in enumerate(lines) if item.box[1] < 70 and expected.match(item.text)]
        if not found:
            continue
        start = found[0]
        caption = lines[start:start + 2]
        continuation = bool(re.search(r"\bcontinued\b", " ".join(line.text for line in caption), re.I))
        matches.append({"page": physical, "lines": lines, "continuation": continuation,
                        "caption": " ".join(line.text for line in caption), "caption_box": union([line.box for line in caption])})
    if len(matches) < 2 or matches[0]["continuation"] or not all(match["continuation"] for match in matches[1:]):
        return []
    positions = [part["page"] for part in matches]
    if positions != list(range(positions[0], positions[-1] + 1)):
        return []
    return matches


def role_witnesses(fragment, family):
    lines = fragment["lines"]
    columns = ((265, 309), (311, 361)) if family == "cpi" else ((375, 411), (415, 451))
    expected = (2, 3) if family == "cpi" else (2, 2)
    ylim = (79, 108) if family == "cpi" else (106, 127)
    output = []
    for (left, right), count in zip(columns, expected, strict=True):
        candidates = [l for l in lines if left <= (l.box[0] + l.box[2]) / 2 < right and ylim[0] <= l.box[1] < ylim[1]]
        if family == "cpi":
            patterns = {"relative", "importance", "unadjusted", "percent", "change"}
            candidates = [l for l in candidates if l.text.strip().casefold() in patterns]
        pieces = sorted(candidates, key=lambda line: line.box[1])
        if len(pieces) != count:
            return None
        text = " ".join(piece.text for piece in pieces).strip()
        output.append({"text": text, "page": fragment["page"], "box": union([piece.box for piece in pieces])})
    if family == "cpi" and tuple(role["text"] for role in output) != CPI_ROLES:
        return None
    if family == "ppi" and not all(re.match(r"^[A-Z][a-z]+\.?\s+to\s+[A-Z][a-z]+", role["text"]) for role in output):
        return None
    return output


def label_text(raw):
    label = re.split(r"\.(?:\.|\s+\.)", raw, maxsplit=1)[0].rstrip(" .")
    return re.sub(r"(?<=[A-Za-z])\d[,\s\d]*$", "", label).strip()


def labelled_rows(fragment):
    return [(label_text(line.text), line.box) for line in fragment["lines"]
            if 126 <= line.box[1] < 700 and 40 <= line.box[0] < 235 and re.search(r"\.(?:\.|\s+\.)", line.text)]


def ground_row(pdf, fragment, family, counts, source_id):
    columns = ((275, 310), (325, 363)) if family == "cpi" else ((377, 415), (418, 459))
    page = pdf[fragment["page"] - 1]
    options = []
    for label, line_box in labelled_rows(fragment):
        if counts[compact(label)] != 1 or not 10 <= len(label) <= 75:
            continue
        words = page.get_text("words", clip=pymupdf.Rect(0, line_box[1] - 4, page.rect.x1, line_box[3] + 4))
        body = [word for word in words if abs(y(word) - y(line_box)) <= 3]
        cells = [[word for word in body if left <= (word[0] + word[2]) / 2 < right and number(word[4])]
                 for left, right in columns]
        if any(len(group) != 1 for group in cells) or number(cells[0][0][4]) == number(cells[1][0][4]):
            continue
        values = [{"value": number(group[0][4]), "text": group[0][4], "page": fragment["page"], "box": list(group[0][:4])}
                  for group in cells]
        label_words = [word for word in body if word[2] < columns[0][0] and not re.fullmatch(r"[\d.]+", word[4])]
        label_words = sorted(label_words, key=lambda word: word[0])
        while label_words and len(compact(" ".join(word[4] for word in label_words))) > len(compact(label)):
            label_words.pop()
        if not label_words or not compact(label) or not compact(label).startswith(compact(" ".join(w[4] for w in label_words))):
            continue
        # The line witness retains the printed left-label area, and the target values are in separately verified columns.
        label_box = union([word[:4] for word in label_words])
        rank = hashlib.sha256(f"t090-bls-later-row-v1|{source_id}|{label}".encode()).digest()
        options.append((rank, label, {"page": fragment["page"], "bbox": union([label_box, *(v["box"] for v in values)]),
                                      "label_bbox": label_box}, values))
    return min(options, key=lambda item: item[0], default=None)


def construct(path, url, family):
    table = 7 if family == "cpi" else 2
    with pymupdf.open(path) as pdf:
        fragments = printed_fragments(pdf, table)
        if not fragments:
            return None, "no_consecutive_literal_continuation"
        first = fragments[0]
        origin = role_witnesses(first, family)
        if origin is None:
            return None, "unverified_original_roles"
        titles = [role["text"] for role in origin]
        counts = Counter(compact(label) for part in fragments for label, _ in labelled_rows(part))
        for target in fragments[1:]:
            local = role_witnesses(target, family)
            if local is None or [role["text"] for role in local] != titles:
                continue
            match = ground_row(pdf, target, family, counts, path.stem)
            if match is None:
                continue
            _, label, row, values = match
            identity, first_hash = pdf_identity(path)
            ident = f"BLS-{path.stem.upper()}"
            pub = {"id": ident, "pdf": str(path), "pdf_sha256": identity, "table": f"Table {table}",
                   "row_label": label, "roles": titles}
            gold = {"id": ident, "source_family": f"BLS-{family.upper()}-release", "source_url": url,
                    "first_page_sha256": first_hash, "stratum": "repeated_header", "expected": values,
                    "source_headers": origin, "target_headers": local, "values": [value["text"] for value in values], "row": row,
                    "parts": [{"page": part["page"], "bbox": list(pdf[part["page"] - 1].rect),
                               "caption": part["caption"], "caption_box": part["caption_box"]} for part in fragments]}
            return (pub, gold), "admitted"
    return None, "no_distinct_unique_confirmed_continuation_row"


def main():
    FILES.mkdir(parents=True, exist_ok=True)
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    requests = [(family, release) for family, releases in CANDIDATES.items() for release in releases]
    history = json.loads(historical.HISTORY.read_text(encoding="utf-8"))
    used = {"id": set(history["ids"]), "pdf_sha256": set(history["byte"]), "first_page_sha256": set(history["first"])}
    for shard in (historical.OUT, historical.OUT / "cohort_remainder"):
        for filename, fields in (("cohort_input.jsonl", ("id", "pdf_sha256")), ("cohort_reference.jsonl", ("first_page_sha256",))):
            for row in historical.source.read_jsonl(shard / filename):
                for field in fields:
                    used[field].add(row[field])
    public, references, journal = [], [], []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for (family, release), (path, url) in zip(requests, pool.map(get_original, requests), strict=True):
            material, reason = construct(path, url, family)
            event = {"family": family, "release_date": release, "source_url": url, "status": reason}
            if material:
                pub, gold = material
                if pub["id"] in used["id"] or pub["pdf_sha256"] in used["pdf_sha256"] or gold["first_page_sha256"] in used["first_page_sha256"]:
                    event["status"] = "history_or_cohort_duplicate"
                else:
                    public.append(pub)
                    references.append(gold)
                    for field in ("id", "pdf_sha256"):
                        used[field].add(pub[field])
                    used["first_page_sha256"].add(gold["first_page_sha256"])
                event.update(digest=pub["pdf_sha256"], row=pub["row_label"])
            journal.append(event)
    for suffix, data in (("input", public), ("reference", references)):
        target = MANIFESTS / f"cohort_{suffix}.jsonl"
        target.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in data), encoding="utf-8")
    receipt = {"source_indexes": ["https://fraser.stlouisfed.org/title/consumer-price-index-6838",
                                  "https://fraser.stlouisfed.org/title/producer-price-indexes-6837"],
               "selected_originals": len(public), "physical_screen": journal,
               "source_families": Counter(case["source_family"] for case in references),
               "selection": "First eligible continuation with two repeated title roles; deterministic unique physical data row ranked by a fixed ID/label hash. Frozen Table 7 CPI / Table 2 PPI templates. No method output or benchmark answers used.",
               "family_limit": "Monthly releases repeat each template. These constructed lookups test source-domain and typography transfer under repeated headers; they do not measure missing-header transfer or natural QA.",
               "public_sha256": digest(MANIFESTS / "cohort_input.jsonl"), "reference_sha256": digest(MANIFESTS / "cohort_reference.jsonl"),
               "builder_sha256": digest(Path(__file__))}
    save(OUT / "transfer_bls_receipt.json", receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k not in ("selection", "family_limit", "physical_screen")}, ensure_ascii=False))
    print(journal)


if __name__ == "__main__":
    main()
