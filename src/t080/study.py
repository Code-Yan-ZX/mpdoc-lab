"""Run T080 matched visual counting and automatic row boundary comparisons."""

import argparse
import base64
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import gzip
import json
from pathlib import Path
import random
import re
import time
import unicodedata

import httpx
import pymupdf

from src.t053.runtime import save, sha
from src.t078.study import digest, encoded
from src.t079.study import validate_case, write_atomic
from src.t080.service import ART, CONFIG, OUT, PORT, ROOT


ARMS = ("direct", "direct_packet", "auto")
PLAN = OUT / "plan.json"
RESULTS = OUT / "responses.jsonl"
PROTOCOL = ROOT / "research/protocols/T080_automatic_table_bounds.md"
MAX_OUTPUT = 1200
PROMPTS = {
    "direct": (
        'Read the page images and answer the question. Find the target table and its continuation, including '
        'first and last data rows. Count only rows in the requested scope that satisfy the condition. '
        'Return {"count": integer or null, "rows": [{"page": physical page number, '
        '"label": "a distinctive original cell identifying the counted row"}]}. '
        'List exactly the data rows you counted, excluding headings, footnotes and nearby distinct tables.'
    ),
    "direct_packet": (
        'Use the page images to locate the target table and its continuation, including first and last data rows. '
        'Count only rows in the requested scope that satisfy the condition. Return {"count": integer or null, '
        '"ids": ["row ID", ...]}. List exactly the data rows you counted, using the ID from the row inventory. '
        'Exclude headings, footnotes and nearby distinct tables.'
    ),
    "auto": (
        'Use the page images to locate the target table and its continuation. On each visible page with target '
        'data rows, identify the first and last row ID inside each contiguous target table segment as listed '
        'in the row inventory. The endpoints define a physical interval, including both endpoint rows. '
        'Include in-scope endpoints even when their qualification flags are false. Exclude ranges belonging to '
        'nearby distinct tables, headings or footnotes. Omit pages with no target data rows. '
        'If a page has separate target segments, return each as a separate range. '
        'Return only {"ranges": [{"page": physical page number, "first": "first row ID", '
        '"last": "last row ID"}]}. Use row IDs from that page. A one-row segment uses the same ID twice.'
    ),
}


def page_rows(case):
    ordered = defaultdict(list)
    visible = set(case["pages"])
    for row in case["rows"]:
        if row["page"] in visible:
            ordered[row["page"]].append(row)
    return ordered


def model_id(value):
    return value.strip().upper() if isinstance(value, str) else ""


def label_key(value):
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


def canonical_id(value, rows):
    candidate = model_id(value)
    if not candidate or any(row["id"] == candidate for row in rows):
        return candidate
    key = label_key(value)
    matches = [row["id"] for row in rows if label_key(row["label"]) == key]
    return matches[0] if len(matches) == 1 else candidate


def apply_ranges(case, ranges):
    """Expand same-page inclusive spans and count qualified physical rows."""
    if not isinstance(ranges, list):
        raise ValueError("Expected a range list")
    ordered = page_rows(case)
    indices = {row["id"]: (page, i) for page, rows in ordered.items() for i, row in enumerate(rows)}
    covered = set()
    for span in ranges:
        if not isinstance(span, dict) or type(span.get("page")) is not int:
            raise ValueError("Expected a physical page and two row IDs")
        page = span["page"]
        on_page = ordered.get(page, [])
        left = indices.get(canonical_id(span.get("first"), on_page))
        right = indices.get(canonical_id(span.get("last"), on_page))
        if left is None or right is None or left[0] != page or right[0] != page or left[1] > right[1]:
            raise ValueError("Unknown, reversed or off-page row boundary")
        covered.update(row["id"] for row in ordered[page][left[1]:right[1] + 1])
    admitted = [row for rows in ordered.values() for row in rows if row["id"] in covered]
    return [row["id"] for row in admitted], [row["id"] for row in admitted if row["qualifies"]]


def reference_ranges(case):
    parts = case["scope"].get("table_parts")
    if parts:
        return [{"page": part["page"], "first": part["first_id"], "last": part["last_id"]} for part in parts]
    ranges = []
    for page, rows in page_rows(case).items():
        span = None
        for row in rows:
            if row["in_scope"]:
                if span is None:
                    span = {"page": page, "first": row["id"], "last": row["id"]}
                    ranges.append(span)
                span["last"] = row["id"]
            else:
                span = None
    return ranges


def freeze_images(case, document):
    images = []
    for number in case["pages"]:
        page = document[number - 1]
        scale = min(150 / 72, 1500 / max(page.rect.width, page.rect.height))
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        raw = pixmap.tobytes("png")
        fingerprint = digest(raw)
        path = ART / "images" / f"{fingerprint}.png"
        if not path.exists():
            write_atomic(path, raw)
        images.append({"page": number, "sha256": fingerprint, "width": pixmap.width, "height": pixmap.height})
    return images


def prepare(cohort):
    if PLAN.exists():
        raise FileExistsError(PLAN)
    cases = [json.loads(line) for line in cohort.read_text().splitlines() if line.strip()]
    if not cases or len({c["id"] for c in cases}) != len(cases) or len({c["pdf_sha256"] for c in cases}) != len(cases):
        raise ValueError("Expected one case per original PDF")
    if sum(c.get("scope_kind") == "table" for c in cases) <= len(cases) / 2:
        raise ValueError("Expected a majority of whole continued-table questions")
    for case in cases:
        pdf = Path(case["pdf"]).resolve(strict=True)
        if sha(pdf) != case["pdf_sha256"]:
            raise ValueError(f"Original PDF changed: {case['id']}")
        ids = [row["id"] for row in case["rows"]]
        if len(set(ids)) != len(ids) or any(not re.fullmatch(r"R[0-9]{3,}", key) for key in ids):
            raise ValueError(f"Row identities must be unique positional anchors: {case['id']}")
        for row in case["rows"]:
            if not row.get("label") or any(type(row.get(axis)) not in (int, float) or not 0 <= row[axis] <= 1
                                           for axis in ("x_fraction", "y_fraction")):
                raise ValueError(f"Missing original label or visual location: {case['id']} {row['id']}")
        visible = set(case["pages"])
        if not set(case["scope"]["pages"]) <= visible:
            raise ValueError(f"Fixed views do not cover the reference: {case['id']}")
        gold_scope, gold_counted = apply_ranges(case, reference_ranges(case))
        if len(gold_counted) != case["answer"] or set(gold_scope) != {row["id"] for row in case["rows"] if row["in_scope"]}:
            raise ValueError(f"Range algebra disagrees with frozen row annotations: {case['id']}")
        with pymupdf.open(pdf) as document:
            validate_case(case, document)
            case.update(pdf=str(pdf), n_pages=len(document), images=freeze_images(case, document))
        case["seed"] = int(digest(case["id"].encode())[:7], 16)
    dependencies = [cohort, PROTOCOL, Path(__file__).resolve(), ROOT / "src/t080/score.py",
                    ROOT / "src/t080/service.py", ROOT / "src/t079/study.py", ROOT / "src/t078/study.py",
                    OUT / "services/reader/plan.json"]
    builder = ROOT / "src/t080/cohort.py"
    if builder.exists():
        dependencies.append(builder)
    save(PLAN, {"experiment": "T080", "created_unix": time.time(), "arms": list(ARMS),
                "decode": {"model": CONFIG["model_alias"], "temperature": 0, "max_tokens": MAX_OUTPUT,
                           "chat_template_kwargs": {"enable_thinking": False},
                           "response_format": {"type": "json_object"}},
                "sources": {str(p): sha(p) for p in dependencies}, "cases": cases})
    print(f"Frozen {len(cases)} PDFs: {sha(PLAN)}", flush=True)


def load_plan():
    raw = PLAN.read_bytes()
    plan = json.loads(raw)
    if plan["experiment"] != "T080" or plan["arms"] != list(ARMS):
        raise RuntimeError("Wrong plan")
    for path, fingerprint in plan["sources"].items():
        if sha(path) != fingerprint:
            raise RuntimeError(f"Frozen dependency changed: {path}")
    return plan, digest(raw)


def inventory(case):
    rows = [{"id": row["id"], "page": page, "label": row["label"],
             "x_percent": round(row["x_fraction"] * 100, 1), "y_percent": round(row["y_fraction"] * 100, 1),
             "qualifies": row["qualifies"]}
            for page, items in page_rows(case).items() for row in items]
    return ("\nVerified candidate row inventory in physical row order on each page. It includes relevant "
            "rows from different tables. Positions are approximate percentages from the left and top "
            "of the page. Qualification refers only to the requested value condition.\n" + encoded(rows).decode())


def request(plan, case, arm):
    header = (f"Question: {case['question']}\nThis PDF has {case['n_pages']} physical pages. "
              "Use physical page numbers printed above each image.\n" + PROMPTS[arm])
    parts = [{"type": "text", "text": header}]
    if arm in ("direct_packet", "auto"):
        parts.append({"type": "text", "text": inventory(case)})
    for image in case["images"]:
        raw = (ART / "images" / f"{image['sha256']}.png").read_bytes()
        if digest(raw) != image["sha256"]:
            raise RuntimeError(f"Changed page image: {case['id']}")
        parts.extend(({"type": "text", "text": f"Physical PDF page {image['page']}"},
                      {"type": "image_url", "image_url": {"detail": "high", "url": "data:image/png;base64,"
                                                                            + base64.b64encode(raw).decode()}}))
    return encoded(plan["decode"] | {"seed": case["seed"], "messages": [{"role": "user", "content": parts}]})


def fetch(client, wire):
    try:
        response = client.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", content=wire,
                               headers={"Content-Type": "application/json"})
    except httpx.HTTPError as error:
        return {"status": None, "transport": type(error).__name__}
    try:
        body = response.json()
    except ValueError:
        body = {"non_json_text": response.text[:10000]}
    return {"status": response.status_code, "body": body}


def transact(plan, fingerprint, case, arm, client):
    data = request(plan, case, arm)
    identity = {"request_sha256": digest(data), "plan_sha256": fingerprint}
    path = ART / "wire" / case["id"] / f"{arm}.json.gz"
    if path.exists():
        wire = json.loads(gzip.decompress(path.read_bytes()))
        if any(wire[key] != value for key, value in identity.items()):
            raise RuntimeError(f"Request differs from its archive: {path}")
        return wire
    if client is None:
        raise FileNotFoundError(path)
    attempts = []
    for number in range(1, 4):
        recorded = path.with_suffix(f".attempt-{number}.json")
        begun = path.with_suffix(f".attempt-{number}.started")
        if begun.exists():
            marker = json.loads(begun.read_bytes())
            if any(marker[key] != value for key, value in identity.items()):
                raise RuntimeError(f"Interrupted request differs from frozen plan: {path}")
            attempt = (json.loads(recorded.read_bytes()) if recorded.exists() else
                       {"status": None, "transport": "InterruptedAttempt", "started_unix": marker["started_unix"]})
        else:
            started = time.time()
            write_atomic(begun, encoded(identity | {"started_unix": started}))
            attempt = fetch(client, data) | {"started_unix": started, "elapsed_seconds": time.time() - started}
        if not recorded.exists():
            write_atomic(recorded, encoded(attempt))
        attempts.append(attempt)
        if attempt["status"] not in (None, 502, 503, 504):
            break
    wire = identity | {"id": case["id"], "arm": arm, "attempts": attempts,
                       "image_sha256": [i["sha256"] for i in case["images"]]}
    write_atomic(path, gzip.compress(encoded(wire), mtime=0))
    return wire


def words(value):
    return re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold())


def link_references(case, references):
    if not isinstance(references, list):
        return None
    pages = page_rows(case)
    ids = []
    for index, ref in enumerate(references):
        if not isinstance(ref, dict) or not isinstance(ref.get("label"), str) or type(ref.get("page")) is not int:
            ids.append(f"unmatched:{index}")
            continue
        text = ref["label"]
        key = words(text)
        candidates = [(r["id"], words(r["label"])) for r in pages[ref["page"]]]
        matches = [row_id for row_id, label in candidates if label == key and key]
        if not matches and len(key) >= 2 and sum(map(len, key)) >= 8:
            matches = [row_id for row_id, label in candidates if label[:len(key)] == key or
                       (len(label) >= 2 and sum(map(len, label)) >= 8 and key[:len(label)] == label)]
        ids.append(matches[0] if len(matches) == 1 else f"unmatched:{ref['page']}:{text}")
    return ids


def parsed(case, wire):
    attempt = wire["attempts"][-1]
    http_status = attempt["status"]
    body = attempt.get("body") or {}
    result = {k: wire[k] for k in ("id", "arm", "request_sha256", "image_sha256")}
    result.update(answer=None, included_ids=None, scope_ids=None, bounds=None, finish_reason=None,
                  http_status=http_status, attempts=len(wire["attempts"]), usage=body.get("usage"),
                  status="transport" if http_status in (None, 502, 503, 504) else "http_error")
    if http_status != 200:
        return result
    choice = (body.get("choices") or [{}])[0]
    result["finish_reason"] = choice.get("finish_reason")
    try:
        obj = json.loads((choice.get("message") or {}).get("content") or "")
    except (ValueError, TypeError):
        obj = None
    if not isinstance(obj, dict):
        result["status"] = "length" if result["finish_reason"] == "length" else "invalid_json"
        return result
    if wire["arm"] == "auto":
        result["bounds"] = obj.get("ranges")
        try:
            scope, included = apply_ranges(case, result["bounds"])
        except ValueError as error:
            result.update(status="invalid_boundary", message=str(error))
            return result
        result.update(answer=len(included), scope_ids=scope, included_ids=included, status="ok")
    else:
        if wire["arm"] == "direct":
            result["visual_references"] = obj.get("rows")
            result["included_ids"] = link_references(case, obj.get("rows"))
        elif isinstance(obj.get("ids"), list) and all(isinstance(key, str) for key in obj["ids"]):
            visible_rows = [row for items in page_rows(case).values() for row in items]
            result["included_ids"] = [canonical_id(key, visible_rows) or f"unmatched:{i}"
                                      for i, key in enumerate(obj["ids"])]
        answer = obj.get("count")
        if type(answer) is int and answer >= 0:
            result.update(answer=answer, status="ok")
        else:
            result["status"] = "abstain" if "count" in obj and answer is None else "invalid_answer"
    return result


def collect(plan, fingerprint, client, workers):
    cases = list(plan["cases"])
    random.Random(8001).shuffle(cases)
    tasks = []
    for case in cases:
        arms = list(ARMS)
        random.Random(case["seed"]).shuffle(arms)
        tasks.extend((case, arm) for arm in arms)
    rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(transact, plan, fingerprint, case, arm, client): case for case, arm in tasks}
        for job in as_completed(jobs):
            row = parsed(jobs[job], job.result())
            rows.append(row)
            if client is not None:
                print(f"{len(rows)}/{len(tasks)} {row['id']} {row['arm']} {row['status']}", flush=True)
    by_arm = {arm: i for i, arm in enumerate(ARMS)}
    data = b"".join(encoded(row) + b"\n" for row in sorted(rows, key=lambda r: (r["id"], by_arm[r["arm"]])))
    if RESULTS.exists() and RESULTS.read_bytes() != data:
        raise RuntimeError("Raw replay differs from settled responses")
    write_atomic(RESULTS, data)
    print(f"Verified {len(rows)} archived responses: {sha(RESULTS)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "replay"))
    parser.add_argument("--cohort", type=Path, default=OUT / "cohort.jsonl")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=4)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / ".study.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "prepare":
            prepare(args.cohort.resolve(strict=True))
            return
        plan, fingerprint = load_plan()
        if args.action == "replay":
            collect(plan, fingerprint, None, args.workers)
            return
        with httpx.Client(timeout=httpx.Timeout(210.0, connect=5.0), trust_env=False) as client:
            collect(plan, fingerprint, client, args.workers)


if __name__ == "__main__":
    main()
