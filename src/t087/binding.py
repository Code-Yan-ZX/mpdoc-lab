"""Identify and test source-header to numeric-cell links on T087 evidence."""

import argparse
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from hashlib import sha256
from itertools import product
import json
import math
import os
from pathlib import Path
import random
import re
from time import perf_counter
import unicodedata


OUT = Path("research/results/T087")
EVIDENCE = OUT / "evidence.jsonl"
HEADER_VIEWS = OUT / "header_views.jsonl"
REFERENCE = OUT / "cohort_reference.jsonl"
REQUESTS = OUT / "binding_requests.jsonl"
GEOMETRY = OUT / "binding_geometry.jsonl"
MODEL_RAW = OUT / "binding_model.jsonl"
SCORED = OUT / "binding_scored.jsonl"
SUMMARY = OUT / "binding_summary.json"
MAX_DISTANCE = 0.15
MAX_OUTPUT = 32
METHODS = {"direct": "free", "explicit": "binding"}
ORDERS = {"original": (0, 1), "swapped": (1, 0)}
TOKEN = re.compile(r"[a-z0-9]+|[%αβγ∆Δ≥≤><]", re.IGNORECASE)


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def keyed(rows):
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate document identifier")
    return by_id


def write_rows(path, rows):
    with path.open("x", encoding="utf-8") as dest:
        for row in rows:
            dest.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, value):
    with path.open("x", encoding="utf-8") as dest:
        json.dump(value, dest, ensure_ascii=False, indent=2)
        dest.write("\n")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def _terms(text):
    return TOKEN.findall(unicodedata.normalize("NFKC", text).casefold())


def _label_match(role, text):
    wanted = _terms(role)
    seen = _terms(text)
    if not wanted or not seen:
        return 0.0
    if "".join(wanted) == "".join(seen):
        return 1.0
    if len(wanted) < 2 or not len(wanted) <= len(seen) <= len(wanted) + 2:
        return 0.0
    if all(word == seen[index] for index, word in enumerate(wanted)):
        return 0.85
    return 0.0


def _cell_x(box, part_bbox):
    x0, _, x1, _ = part_bbox
    if x1 <= x0:
        raise ValueError("Expected positive physical table width")
    return ((box[0] + box[2]) / 2 - x0) / (x1 - x0)


def _header_views(case):
    views = list(case.get("header_views") or [])
    local = case.get("local")
    if local and all(view["id"] != local["id"] for view in views):
        views.append(local)
    return sorted({view["id"]: view for view in views}.values(),
                  key=lambda view: (view["page"], view["id"]))


def load_evidence():
    cases = keyed(read_rows(EVIDENCE))
    headers = keyed(read_rows(HEADER_VIEWS))
    if not headers.keys() <= cases.keys():
        raise ValueError("Header view references an unknown evidence record")
    return [case | {"header_views": headers.get(case_id, {}).get("views", [])}
            for case_id, case in cases.items()]


def _numeric_cells(case):
    numeric = [cell for cell in (case.get("row") or {}).get("cells", []) if cell["value"] is not None]
    cells = {cell["id"]: cell for cell in numeric}
    if len(cells) != len(numeric):
        raise ValueError(f"Duplicate numeric cell identity: {case['id']}")
    return cells


def _header_texts(view, part):
    """Yield observed cells and adjacent-line concatenations in the same column."""
    rows = sorted(view.get("rows") or [], key=lambda row: row["bbox"][1])
    for index, row in enumerate(rows):
        for first in row["cells"]:
            yield first
            header = first.copy()
            x = _cell_x(first["box"], part)
            for following in rows[index + 1:index + 3]:
                gap = following["bbox"][1] - header["box"][3]
                if gap > 16:
                    break
                nearby = [
                    cell for cell in following["cells"]
                    if abs(_cell_x(cell["box"], part) - x) <= .04
                ]
                if not nearby:
                    break
                next_cell = min(nearby, key=lambda cell: (abs(_cell_x(cell["box"], part) - x), cell["id"]))
                header = {"id": header["id"] + "+" + next_cell["id"],
                          "text": header["text"] + " " + next_cell["text"],
                          "box": [min(header["box"][i], next_cell["box"][i]) for i in range(2)]
                                 + [max(header["box"][i], next_cell["box"][i]) for i in range(2, 4)]}
                yield header


def links(case, header_views=None, roles=None):
    """Return role-major links from observed headers to observed numeric cells."""
    if roles is None:
        roles = case["roles"]
    if header_views is None:
        header_views = _header_views(case)
    target = case.get("target_part")
    numeric = _numeric_cells(case)
    if not numeric or not target:
        return [[] for _ in roles]

    row_page = case["row"]["page"]
    calculated = [[] for _ in roles]
    for view in header_views:
        if view.get("caption_number") is not None and view.get("table_match") is False:
            continue
        part = view.get("part_bbox")
        if part is None and view["page"] == target["page"]:
            part = target["bbox"]
        if part is None:
            continue
        for header in _header_texts(view, part):
            for role_index, role in enumerate(roles):
                match = _label_match(role, header["text"])
                if match <= 0:
                    continue
                header_x = _cell_x(header["box"], part)
                for candidate_id, cell in numeric.items():
                    distance = abs(header_x - _cell_x(cell["box"], target["bbox"]))
                    if distance > MAX_DISTANCE:
                        continue
                    same_page = view["page"] == row_page
                    score = round(2 * match - 4 * distance + 0.05 * same_page, 8)
                    calculated[role_index].append({
                        "candidate_id": candidate_id, "header_id": view["id"],
                        "header_cell_id": header.get("id"),
                        "header_page": view["page"], "header_box": header["box"],
                        "cell_page": row_page, "cell_box": cell["box"],
                        "distance": round(distance, 8), "match": match, "score": score,
                    })
    return [sorted(group, key=lambda item: (
        -item["score"], item["header_page"], item["header_box"], item["candidate_id"],
    )) for group in calculated]


def select(case, header_views=None, roles=None):
    """Find the best distinct-cell assignment, retaining individually observed links."""
    if roles is None:
        roles = case["roles"]
    assert len(roles) == 2
    best_for_cell = [{edge["candidate_id"]: edge for edge in reversed(edges)}
                     for edges in links(case, header_views, roles)]
    role_order = sorted(range(len(roles)), key=lambda index: roles[index])

    def key(pair):
        return (
            -sum(edge is not None for edge in pair),
            -math.fsum(edge["score"] for edge in pair if edge),
            tuple(pair[index]["candidate_id"] if pair[index] else "" for index in role_order),
        )

    pairs = product(*(list(edges.values()) + [None] for edges in best_for_cell))
    chosen = min((pair for pair in pairs if not all(pair)
                  or pair[0]["candidate_id"] != pair[1]["candidate_id"]), key=key)
    return {"candidate_ids": [edge["candidate_id"] if edge else None for edge in chosen],
            "edges": list(chosen)}


def _public_cells(cells):
    return [{"id": cell.get("id"), "text": cell["text"],
             "box": [round(x, 2) for x in cell["box"]]} for cell in cells]


def public_observation(case):
    row = case.get("row")
    headers = [
        {"id": view["id"], "page": view["page"], "part_bbox": view.get("part_bbox"),
         "caption_number": view.get("caption_number"), "kind": view.get("kind"),
         "rows": [_public_cells(item["cells"]) for item in view.get("rows") or []]}
        for view in _header_views(case)
    ]
    target = case.get("target_part")
    return {"table": case["table"], "target_row": case["row_label"],
            "row_page": row["page"] if row else None,
            "row_cells": _public_cells(row["cells"]) if row else [],
            "row_table_bounds": target["bbox"] if target else None,
            "numeric_candidate_ids": sorted(_numeric_cells(case)), "headers": headers}


PROMPT = """Identify the two numeric cells in the one target row under the requested column titles. An earlier page may carry the title for a continued table. Each cell has its physical page and PDF box where available. Return exactly one JSON array of two numeric candidate IDs in requested order (e.g. ["C03","C01"]), using null for an unsupported role. Never return a value or a header ID.
Requested columns: {roles}
Original evidence: {evidence}"""


def build_requests(cases):
    for case in cases:
        public = public_observation(case)
        serialized = json.dumps(public, ensure_ascii=False, separators=(",", ":"))
        has_candidates = bool(public["numeric_candidate_ids"])
        evidence_hash = sha256(serialized.encode()).hexdigest()
        for order, positions in ORDERS.items():
            roles = [case["roles"][index] for index in positions]
            common = PROMPT.format(roles=json.dumps(roles, ensure_ascii=False), evidence=serialized)
            assignment = select(case, roles=roles)
            proposed = []
            for edges in links(case, roles=roles):
                distinct = {edge["candidate_id"]: edge for edge in reversed(edges)}
                ranked = sorted(distinct.values(), key=lambda edge: (-edge["score"], edge["candidate_id"]))
                proposed.append([dict(cell=edge["candidate_id"], probe=edge["header_id"],
                                      title_cells=edge["header_cell_id"].split("+"))
                                 for edge in ranked[:3]])
            bound = (
                "\nExplicit candidate links from observed headers and horizontal alignment, in role order: "
                + json.dumps(proposed, separators=(",", ":"))
                + "\nBest distinct-cell binding: "
                + json.dumps(assignment["candidate_ids"], separators=(",", ":"))
                + ". Use the linked cell when supported by the evidence and return null for a missing link "
                  "unless the observed cells establish the relationship."
            )
            for arm, prompt in (("direct", common), ("explicit", common + bound)):
                yield {"id": case["id"], "arm": arm, "order": order, "roles": roles,
                       "prompt": prompt, "evidence_sha256": evidence_hash,
                       "allowed_ids": public["numeric_candidate_ids"],
                       "eligible_for_model": has_candidates}


def parse_response(text, candidate_ids):
    array = re.search(r"\[[^\[\]]*\]", text)
    if not array:
        return None
    try:
        items = json.loads(array[0])
    except json.JSONDecodeError:
        return None
    if len(items) != 2 or any(item is not None and item not in candidate_ids for item in items):
        return None
    if items[0] is not None and items[0] == items[1]:
        return None
    return items


def prepare():
    cases = load_evidence()
    variants = []
    for case in cases:
        original = select(case)["candidate_ids"]
        swapped = select(case, roles=case["roles"][::-1])["candidate_ids"]
        if original != swapped[::-1]:
            raise ValueError(f"Role exchange did not invert binding: {case['id']}")
        reversed_views = _header_views(case)[::-1]
        if original != select(case, header_views=reversed_views)["candidate_ids"]:
            raise ValueError(f"View reordering changed the binding: {case['id']}")
        for order, positions in ORDERS.items():
            roles = [case["roles"][index] for index in positions]
            variants.append({"id": case["id"], "arm": "geometry", "order": order, **select(case, roles=roles)})
    write_rows(GEOMETRY, variants)
    write_rows(REQUESTS, build_requests(cases))
    write_json(OUT / "binding_freeze.json", {
        "case_count": len(cases), "plan": "same observed inputs and same model backbone",
        "candidate_iou_threshold": .5, "arms": ["geometry", *METHODS],
        "method_sha256": digest(Path(__file__)), "evidence_sha256": digest(EVIDENCE),
        "header_views_sha256": digest(HEADER_VIEWS),
        "requests_sha256": digest(REQUESTS), "geometry_sha256": digest(GEOMETRY),
    })


def run_model(checkpoint, device, cpu_threads):
    import torch
    from transformers import AutoTokenizer, Qwen2_5_VLForConditionalGeneration

    if MODEL_RAW.exists():
        raise FileExistsError(f"Preserving existing physical predictions: {MODEL_RAW}")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA device unavailable")
    torch.set_num_threads(cpu_threads)
    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(.25, 0)
    model_device = "cuda:0" if device == "cuda" else "cpu"
    requests = [item for item in read_rows(REQUESTS) if item["eligible_for_model"]]
    frozen = json.loads((OUT / "binding_freeze.json").read_text(encoding="utf-8"))
    if digest(REQUESTS) != frozen["requests_sha256"]:
        raise ValueError("Frozen requests changed")
    started = perf_counter()
    write_json(OUT / "binding_model_config.json", {
        "checkpoint": str(checkpoint.resolve()), "requests_sha256": digest(REQUESTS),
        "config_sha256": digest(checkpoint / "config.json"),
        "weight_index_sha256": digest(checkpoint / "model.safetensors.index.json"),
        "device": model_device, "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "pid": os.getpid(), "dtype": "bfloat16", "attn_implementation": "sdpa",
        "max_new_tokens": MAX_OUTPUT, "requests": len(requests), "input_modality": "text",
    })
    if not requests:
        return
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        checkpoint, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="sdpa", device_map={"": model_device},
    ).eval()
    totals = {arm: {"calls": 0, "input_tokens": 0, "output_tokens": 0} for arm in METHODS}
    with torch.inference_mode(), MODEL_RAW.open("x", encoding="utf-8") as dest:
        for ordinal, request in enumerate(requests, 1):
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": request["prompt"]}],
                tokenize=False, add_generation_prompt=True,
            )
            inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            model_inputs = {key: inputs[key].to(model_device) for key in ("input_ids", "attention_mask")}
            n_input = model_inputs["input_ids"].shape[1]
            before = perf_counter()
            completion = model.generate(**model_inputs, do_sample=False, max_new_tokens=MAX_OUTPUT,
                                        pad_token_id=tokenizer.eos_token_id)
            output = completion[0, n_input:]
            raw = tokenizer.decode(output, skip_special_tokens=True)
            record = {key: request[key] for key in ("id", "arm", "order", "evidence_sha256")}
            record.update(raw=raw, input_tokens=n_input, output_tokens=len(output),
                          hit_output_cap=len(output) == MAX_OUTPUT,
                          inference_seconds=perf_counter() - before)
            dest.write(json.dumps(record, ensure_ascii=False) + "\n")
            dest.flush()
            total = totals[request["arm"]]
            total["calls"] += 1
            total["input_tokens"] += n_input
            total["output_tokens"] += len(output)
            print(f"{ordinal}/{len(requests)} {request['id']} {request['arm']}", flush=True)
    write_json(OUT / "binding_model_execution.json", {
        "model_wall_seconds": perf_counter() - started, "totals": totals,
        "peak_torch_allocated_bytes": (torch.cuda.max_memory_allocated() if device == "cuda" else None),
        "raw_sha256": digest(MODEL_RAW),
    })


def iou(first, second):
    lo = [max(first[i], second[i]) for i in range(2)]
    hi = [min(first[i + 2], second[i + 2]) for i in range(2)]
    intersection = max(0, hi[0] - lo[0]) * max(0, hi[1] - lo[1])
    areas = [(box[2] - box[0]) * (box[3] - box[1]) for box in (first, second)]
    return intersection / (sum(areas) - intersection) if intersection else 0.


def exact_value(candidate, expected):
    if candidate is None:
        return False
    try:
        return (Decimal(candidate[0]), candidate[1]) == (Decimal(expected[0]), expected[1])
    except (InvalidOperation, TypeError):
        return False


def check_candidate(case, cell, gold):
    if cell is None:
        return False, False
    same_value = exact_value(cell["value"], gold["value"])
    same_source = case["row"]["page"] == gold["page"] and iou(cell["box"], gold["box"]) >= .5
    return same_value, same_value and same_source


def oracle_in_pool(case, expected):
    """Select only automatically observed candidates matching independently held-out truth."""
    cells = _numeric_cells(case)
    names = [
        sorted(cell_id for cell_id, cell in cells.items() if check_candidate(case, cell, item)[1])
        for item in expected
    ]
    pairs = product(*(group + [None] for group in names))
    chosen = min((pair for pair in pairs if not all(pair) or pair[0] != pair[1]),
                 key=lambda pair: (-sum(item is not None for item in pair),
                                   tuple(item or "" for item in pair)))
    return list(chosen)


def summarize(rows):
    by_arm = defaultdict(list)
    for row in rows:
        by_arm[row["arm"]].append(row)
    table = {}
    for arm, records in by_arm.items():
        stages = defaultdict(list)
        for row in records:
            stages[row["stratum"]].append(row)
        pairs = defaultdict(list)
        for row in records:
            pairs[row["id"]].append(row)
        table[arm] = {
            "queries": len(records), "joint_value": sum(row["joint_value"] for row in records),
            "joint_source": sum(row["joint_source"] for row in records),
            "joint_header_and_source": (sum(row["joint_header_and_source"] is True for row in records)
                                        if arm == "geometry" else None),
            "source_roles": sum(sum(row["source_hits"]) for row in records),
            "both_orders_joint_source": sum(len(pair) == 2 and all(x["joint_source"] for x in pair)
                                            for pair in pairs.values()),
            "changed_role_order": sum(
                len(pair) == 2 and pair[0]["candidate_ids"][::-1] == pair[1]["candidate_ids"]
                and all(pair[0]["candidate_ids"]) for pair in pairs.values()
            ),
            "statuses": {status: sum(row["status"] == status for row in records)
                         for status in sorted({row["status"] for row in records})},
            "strata": {stratum: {"queries": len(group),
                                 "joint_source": sum(row["joint_source"] for row in group)}
                       for stratum, group in stages.items()},
        }
    return table


def paired(rows, candidate, control):
    arms = {
        arm: {(row["id"], row["order"]): row["joint_source"]
              for row in rows if row["arm"] == arm}
        for arm in (candidate, control)
    }
    if arms[candidate].keys() != arms[control].keys():
        raise ValueError("Inconsistent paired experimental denominators")
    blocks = defaultdict(list)
    for case_id, order in arms[candidate]:
        change = int(arms[candidate][case_id, order]) - int(arms[control][case_id, order])
        blocks[case_id].append(change)
    if not blocks:
        return None
    samples = [sum(values) for _, values in sorted(blocks.items())]
    observations = [difference for block in blocks.values() for difference in block]
    rng = random.Random(8701)
    rates = sorted(100 * sum(rng.choices(samples, k=len(samples))) / len(observations)
                   for _ in range(10000))
    return {"query_wins": observations.count(1), "query_losses": observations.count(-1),
            "net_pdfs": sum(value > 0 for value in samples) - sum(value < 0 for value in samples),
            "pdf_cluster_bootstrap_95_pp": [rates[249], rates[9749]]}


def score():
    freeze = json.loads((OUT / "binding_freeze.json").read_text(encoding="utf-8"))
    for file, key in ((EVIDENCE, "evidence_sha256"), (HEADER_VIEWS, "header_views_sha256"),
                      (GEOMETRY, "geometry_sha256"),
                      (REQUESTS, "requests_sha256")):
        if digest(file) != freeze[key]:
            raise ValueError(f"Frozen input changed: {file}")
    evidence = keyed(load_evidence())
    reference = keyed(read_rows(REFERENCE))
    if evidence.keys() != reference.keys():
        raise ValueError("Evidence/reference case mismatch")
    predictions = read_rows(GEOMETRY)
    requests = read_rows(REQUESTS)
    if MODEL_RAW.is_file():
        model_index = {(row["id"], row["arm"], row["order"]): row for row in read_rows(MODEL_RAW)}
        for request in requests:
            key = (request["id"], request["arm"], request["order"])
            if key not in model_index:
                if request["eligible_for_model"]:
                    raise ValueError(f"Model result missing for {key}")
                predictions.append({"id": key[0], "arm": key[1], "order": key[2],
                                    "candidate_ids": [None, None], "status": "no_numeric_candidates"})
                continue
            row = model_index[key]
            if row["evidence_sha256"] != request["evidence_sha256"]:
                raise ValueError(f"Observed inputs changed in model call: {key}")
            parsed = parse_response(row["raw"], request["allowed_ids"])
            predictions.append({
                "id": key[0], "arm": key[1], "order": key[2],
                "candidate_ids": parsed or [None, None],
                "status": ("ok" if any(parsed or []) else "abstention") if parsed else "invalid_output",
            })
    records = []
    for row in list(predictions):
        if row["arm"] == "geometry":
            case = evidence[row["id"]]
            ref = reference[row["id"]]
            expected = [ref["expected"][index] for index in ORDERS[row["order"]]]
            predictions.append({"id": row["id"], "order": row["order"], "arm": "oracle_in_pool",
                                "candidate_ids": oracle_in_pool(case, expected)})
    for row in predictions:
        case = evidence[row["id"]]
        ref = reference[row["id"]]
        cells = _numeric_cells(case)
        targets = [ref["expected"][index] for index in ORDERS[row["order"]]]
        predictions_with_sources = [cells.get(candidate) for candidate in row["candidate_ids"]]
        value_hits, source_hits = zip(*(
            check_candidate(case, cell, gold)
            for cell, gold in zip(predictions_with_sources, targets, strict=True)
        ), strict=True)
        header_hits = None
        if "edges" in row:
            reference_headers = [
                [candidate for candidate in (ref["source_headers"][index], ref["target_headers"][index])
                 if candidate is not None]
                for index in ORDERS[row["order"]]
            ]
            header_hits = [
                bool(edge and any(edge["header_page"] == target["page"]
                                  and iou(edge["header_box"], target["box"]) >= .5
                                  for target in choices))
                for edge, choices in zip(row["edges"], reference_headers, strict=True)
            ]
        status = row.get("status", "ok" if any(row["candidate_ids"]) else "unresolved")
        records.append({**row, "predicted_cells": predictions_with_sources,
                        "status": status, "stratum": ref["stratum"], "value_hits": value_hits,
                        "source_hits": source_hits, "header_hits": header_hits,
                        "joint_value": all(value_hits), "joint_source": all(source_hits),
                        "joint_header_and_source": (all(header_hits) and all(source_hits)
                                                    if header_hits is not None else None)})
    comparison = paired(records, "explicit", "direct")
    scored = SCORED if MODEL_RAW.is_file() else OUT / "binding_cpu_scored.jsonl"
    summary = SUMMARY if MODEL_RAW.is_file() else OUT / "binding_cpu_summary.json"
    write_rows(scored, records)
    write_json(summary, {"documents": len(evidence), "scores": summarize(records),
                         "explicit_vs_direct": comparison, "model_evaluated": MODEL_RAW.is_file(),
                         "reference_sha256": digest(REFERENCE), "scored_sha256": digest(scored)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run", "score"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--model", type=Path, default=Path("../artifacts/models/Qwen2.5-VL-3B-Instruct"))
    args = parser.parse_args()
    if args.stage == "run":
        run_model(args.model, args.device, args.cpu_threads)
    else:
        {"prepare": prepare, "score": score}[args.stage]()


if __name__ == "__main__":
    main()
