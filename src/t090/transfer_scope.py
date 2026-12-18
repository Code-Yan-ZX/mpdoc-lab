"""Read original labelled natural-QA pages and audit the scope of column transport."""
from __future__ import annotations

from ast import literal_eval
from collections import Counter
import json
from pathlib import Path
import re
import struct
from time import perf_counter

import pymupdf
import pyarrow.parquet as parquet

from src.t079.cohort import digest
from src.t081.pair_rules import CAPTION, page_lines

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT.parent / "artifacts"
OUT = ROOT / "research/results/T090"
PARQUET = ART / "datasets/MMLongBench-Doc/data/train-00000-of-00001.parquet"
DOCUMENTS = ART / "datasets/MMLongBench-Doc/documents"
MP_SOURCE = ART / "T090/transfer/mp_annotations.json"
EXTRACTBENCH = ART / "T090/transfer/extractbench"
OPERATIONS = re.compile(
    r"\b(?:difference|change|increas\w*|decreas\w*|subtract\w*|differ\w*|exceed\w*|compar\w*|"
    r"outnumber\w*|higher|lower|how many more|how many less|how much more|how much less|percentage points|ratio)\b", re.I
)
CONTINUED = re.compile(r"^\s*table\s+[a-z0-9.-]+\s*[.(:—–-]*\s*cont(?:inued)?\b", re.I)


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def page_observations(page, physical):
    lines = page_lines(page)
    captions = [{"text": line.text, "box": line.box} for line in lines if CAPTION.match(line.text.strip())]
    return {"page": physical, "page_type": "raster_only" if not lines and page.get_images() else "native_or_mixed",
            "native_lines": len(lines), "vector_shape_count": len(page.get_drawings()),
            "numbered_captions": captions, "lines": [{"text": line.text, "box": line.box} for line in lines]}


def natural():
    rows = parquet.read_table(PARQUET, columns=["doc_id", "question", "answer_format",
                                              "evidence_sources", "evidence_pages"]).to_pylist()
    metadata, selected, read_pages = Counter(), [], set()
    observations = {}
    for index, row in enumerate(rows):
        sources = literal_eval(row["evidence_sources"])
        pages = literal_eval(row["evidence_pages"])
        numeric = row["answer_format"] in {"Int", "Float"}
        metadata["questions"] += 1
        metadata["with_evidence_pages"] += bool(pages)
        metadata["table_evidence"] += bool(pages) and "Table" in sources
        metadata["numeric_with_table_evidence"] += bool(pages) and "Table" in sources and numeric
        if not (pages and "Table" in sources and numeric and OPERATIONS.search(row["question"])):
            continue
        case = {"index": index, "doc_id": row["doc_id"], "question": row["question"],
                "answer_format": row["answer_format"], "evidence_modalities": sources, "evidence_pages": pages}
        with pymupdf.open(DOCUMENTS / row["doc_id"]) as pdf:
            invalid = [page for page in pages if not 1 <= page <= len(pdf)]
            if invalid:
                raise ValueError(f"Off-document physical page labels for question {index}: {invalid}")
            case["pdf_pages"] = len(pdf)
            case["evidence_keys"] = []
            for physical in pages:
                key = f"{row['doc_id']}#{physical}"
                if key not in read_pages:
                    observations[key] = page_observations(pdf[physical - 1], physical)
                    read_pages.add(key)
                case["evidence_keys"].append(key)
        selected.append(case)
    line_source = ART / "T090/transfer/natural_original_lines.json"
    save(line_source, observations)
    output = {
        "purpose": "Applicability audit of original published questions, not model answer evaluation.",
        "metadata": metadata, "arithmetic_prefilter": OPERATIONS.pattern, "selected": len(selected),
        "prefilter_docs": len({r['doc_id'] for r in selected}), "distinct_physical_pages_reopened": len(read_pages),
        "annotated_page_count_breakdown": Counter(len(x["evidence_pages"]) for x in selected),
        "parquet_sha256": digest(PARQUET), "original_lines": str(line_source), "original_lines_sha256": digest(line_source),
        "official_sources": ["https://github.com/mayubo2333/MMLongBench-Doc", "https://huggingface.co/datasets/yubo2333/MMLongBench-Doc"],
        "rows": selected}
    save(OUT / "transfer_natural_inventory.json", output)
    return output["metadata"] | {"selected": output["selected"], "distinct_physical_pages": len(read_pages)}


def mpdoc():
    data = json.loads(MP_SOURCE.read_bytes())
    eligible = []
    cross_page_by_language = Counter()
    for document in data:
        page_info = document["page_info"]
        attr = page_info["page_attribute"]
        dets = {element["anno_id"]: element for element in document["layout_dets"]}
        pairs, numeric_caption = [], False
        for relation in document["extra"]["relation"]:
            left = dets.get(relation["source_anno_id"], {})
            right = dets.get(relation["target_anno_id"], {})
            if not (relation["relation_type"] == "truncated"
                    and left.get("category_type") == right.get("category_type") == "table"
                    and left["page_id"] != right["page_id"]):
                continue
            earlier_page = min(left["page_id"], right["page_id"])
            captions = [d["text"] for d in dets.values() if d["page_id"] == earlier_page
                        and CAPTION.match(re.sub(r"\s+", " ", d.get("text", "")).strip())]
            numeric_caption = numeric_caption or bool(captions)
            pairs.append({"pages": [left['page_id'], right['page_id']], "earlier_page_numbered_captions": captions})
        if not pairs:
            continue
        cross_page_by_language[attr["language"]] += 1
        eligible.append({"id": page_info["image_path"], "language": attr["language"],
                         "source_category": attr["data_source"], "has_first_fragment_page_numbered_caption": numeric_caption,
                         "table_pairs": pairs})
    directory = MP_SOURCE.parent / "mp_directory.bin"
    central = directory.read_bytes()
    offset = 0
    components = Counter()
    while central[offset:offset + 4] == b"PK\x01\x02":
        name_length, extra_length, comment_length = struct.unpack_from("<HHH", central, offset + 28)
        name = central[offset + 46:offset + 46 + name_length].decode("utf-8")
        components["directories" if name.endswith("/") else Path(name).suffix.casefold()] += 1
        offset += 46 + name_length + extra_length + comment_length
    if central[offset:offset + 4] != b"PK\x05\x06" or sum(components.values()) != struct.unpack_from("<H", central, offset + 10)[0]:
        raise ValueError("Official archive central-directory receipt is incomplete")
    report = {"official_annotation_records": len(data), "official_annotation_sha256": digest(MP_SOURCE),
              "cross_page_table_docs_by_language": cross_page_by_language,
              "english_cross_page_table_docs_with_numbered_caption_on_earlier_page": sum(
                  row["language"] == "english" and row["has_first_fragment_page_numbered_caption"] for row in eligible),
              "published_archive_source": "https://modelscope.cn/datasets/zhoubb/MPDocBench/resolve/master/MPDocBench_data.zip",
              "original_zip_central_directory": {"jpeg_files": components[".jpg"], "directories": components["directories"],
                                                   "pdf_files": components[".pdf"], "central_directory_sha256": digest(directory)},
              "official_annotation_source": "https://github.com/Tongyi-Zhiwen/Qwen-Doc/blob/main/MPDocBench/MPDocBench.json",
              "published_amended_population": "420 publicly released documents out of 433 as documented by the authors",
              "scope_note": "Earlier page means only page coincidence. A numbered caption on that page need not label its truncated table.",
              "source_status": "Table links and images are public, but the archive contains the page renderings. The modified native PDF extractor cannot run on these JPEGs under its existing evidence contract.",
              "rows": eligible}
    save(OUT / "transfer_mpdocbench_scope.json", report)
    return cross_page_by_language


def extractbench():
    result = []
    for path in sorted(EXTRACTBENCH.glob("*.pdf")):
        with pymupdf.open(path) as pdf:
            occurrences, continuation_candidates = Counter(), []
            native = 0
            for physical, page in enumerate(pdf, 1):
                lines = page_lines(page)
                native += bool(lines)
                for line in lines:
                    observed = line.text.strip()
                    match = CAPTION.match(observed)
                    if match:
                        occurrences[match[1].casefold()] += 1
                    if CONTINUED.match(observed):
                        continuation_candidates.append({"page": physical, "line": observed})
            result.append({"name": path.name, "pdf_sha256": digest(path), "physical_pages": len(pdf),
                           "native_pages": native, "numbered_caption_frequency": occurrences,
                           "literal_numbered_continuation_captions": continuation_candidates})
    report = {"source": "https://huggingface.co/datasets/llamaindex/ExtractBench",
              "scope": "Purposive subset of official medium original PDFs. Screen for the frozen numeric caption grammar and printed continuation, leaving unlabeled tables open.",
              "pdfs": len(result), "originals_with_numbered_caption": sum(bool(r['numbered_caption_frequency']) for r in result),
              "originals_with_numbered_continuation": sum(bool(r['literal_numbered_continuation_captions']) for r in result),
              "rows": result}
    save(OUT / "transfer_extractbench_scope.json", report)
    return {k: v for k, v in report.items() if k.startswith("originals") or k == "pdfs"}


if __name__ == "__main__":
    start = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"mmlongbench": natural(), "mpdocbench_cross_page_table": mpdoc(), "extractbench": extractbench(),
                      "elapsed_seconds": perf_counter() - start}, ensure_ascii=False), flush=True)
