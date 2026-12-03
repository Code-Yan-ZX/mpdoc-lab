"""Freeze and run same-image T079 scope × eligibility comparisons."""

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import fcntl
import gzip
import json
import os
from pathlib import Path
import random
import re
import time

import httpx
import pymupdf

from src.t053.runtime import save, sha
from src.t078.study import digest, encoded
from src.t079.service import ART, CONFIG, OUT, PORT, ROOT


PROTOCOL = ROOT / "research/protocols/T079_scope_eligibility.md"
PLAN = OUT / "plan.json"
RESULTS = OUT / "responses.jsonl"
ARMS = ("direct", "00", "10", "01", "11")
PAGE_CAP = 8
MAX_OUTPUT = 1200
COMMON = "Use physical PDF page numbers from the image labels. Count each requested data row once."
STRUCTURED = (
    'Return one JSON object with keys "count", "scope_pages", and "included_ids". '
    'Write the integer count (or null if indeterminable), a list of physical pages in the target scope, '
    'and a list of the rows counted, using their leftmost distinctive printed label as the ID. '
    'Use empty lists only when appropriate. '
    'The scope covers the target table or section. Match the requested condition for each object '
    'independently from whether its row belongs to the target range.'
)


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    temp.replace(path)


def validate_case(case, document):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", case["id"]):
        raise ValueError(f"Invalid case ID: {case['id']}")
    pages = case["pages"]
    scope = case["scope"]
    scope_pages = scope["pages"]
    for series in (pages, scope_pages):
        if not series or series != sorted(set(series)) or not all(type(n) is int and 1 <= n <= len(document) for n in series):
            raise ValueError(f"Invalid physical page list: {case['id']}")
    if len(pages) > PAGE_CAP or len(scope_pages) < 2:
        raise ValueError(f"Invalid visual budget or non-cross-page scope: {case['id']}")
    if not scope.get("description") or not case.get("question") or not (case.get("source_url") or case.get("source")):
        raise ValueError(f"Missing source or scope information: {case['id']}")
    rows = case["rows"]
    if any(not isinstance(row["id"], str) or not row["id"].strip()
           or type(row["qualifies"]) is not bool or type(row["in_scope"]) is not bool
           or row["page"] not in range(1, len(document) + 1)
           or (row["in_scope"] and row["page"] not in scope_pages) for row in rows):
        raise ValueError(f"Invalid annotated row: {case['id']}")
    ids = {row["id"] for row in rows if row["qualifies"] and row["in_scope"]}
    if type(case["answer"]) is not int or case["answer"] != len(ids):
        raise ValueError(f"Frozen answer does not match its source rows: {case['id']}")
    visible = [row for row in rows if row["page"] in pages]
    required = {(True, True), (True, False), (False, True)}
    if not required <= {(r["in_scope"], r["qualifies"]) for r in visible}:
        raise ValueError(f"Insufficient scope and eligibility contrast: {case['id']}")


def render(document, pages):
    images = []
    for number in pages:
        page = document[number - 1]
        scale = min(150 / 72, 1500 / max(page.rect.width, page.rect.height))
        pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
        data = pixmap.tobytes("png")
        fingerprint = digest(data)
        dest = ART / "images" / (fingerprint + ".png")
        if not dest.exists():
            write_atomic(dest, data)
        images.append({"page": number, "sha256": fingerprint,
                       "width": pixmap.width, "height": pixmap.height})
    return images


def prepare(cohort):
    if PLAN.exists():
        raise FileExistsError(PLAN)
    cases = [json.loads(line) for line in cohort.read_text().splitlines() if line.strip()]
    if (not 30 <= len(cases) <= 40 or len({c["id"] for c in cases}) != len(cases)
            or len({c["pdf_sha256"] for c in cases}) != len(cases)):
        raise ValueError("Need 30–40 cases with distinct identifiers and PDF fingerprints")
    for case in cases:
        pdf = Path(case["pdf"]).resolve(strict=True)
        if sha(pdf) != case["pdf_sha256"]:
            raise ValueError(f"PDF changed for {case['id']}")
        with pymupdf.open(pdf) as document:
            validate_case(case, document)
            case["pdf"] = str(pdf)
            case["n_pages"] = len(document)
            case["images"] = render(document, case["pages"])
        case["seed"] = int(digest(case["id"].encode())[:7], 16)
    dependencies = (cohort, PROTOCOL, Path(__file__).resolve(),
                    ROOT / "src/t079/score.py", ROOT / "src/t079/service.py",
                    ROOT / "src/t079/cohort.py", ROOT / "src/t079/interval.py", ROOT / "src/t078/study.py",
                    OUT / "services/reader/plan.json")
    save(PLAN, {"experiment": "T079", "created_unix": time.time(), "max_pages": PAGE_CAP,
                "decode": {"model": CONFIG["model_alias"], "temperature": 0, "max_tokens": MAX_OUTPUT,
                           "chat_template_kwargs": {"enable_thinking": False},
                           "response_format": {"type": "json_object"}},
                "sources": {str(p): sha(p) for p in dependencies}, "arms": list(ARMS), "cases": cases})
    print(f"Frozen {len(cases)} PDFs: {sha(PLAN)}", flush=True)


def load_plan():
    raw = PLAN.read_bytes()
    plan = json.loads(raw)
    if plan["arms"] != list(ARMS):
        raise RuntimeError("Frozen arm order changed")
    for name, expected in plan["sources"].items():
        if sha(name) != expected:
            raise RuntimeError(f"Frozen input changed: {name}")
    return plan, digest(raw)


def request(plan, case, arm):
    rules = ['Return JSON {"count": integer or null}.'] if arm == "direct" else [STRUCTURED]
    if arm in ("10", "11"):
        scope = case["scope"]
        pages = ", ".join(str(n) for n in scope["pages"])
        rules.append(f"Verified target scope on physical pages {pages}. {scope['description']}")
    if arm in ("01", "11"):
        observed = sorted(enumerate(case["rows"]), key=lambda r: (r[1]["page"], r[0]))
        facts = []
        for _, row in observed:
            if row["page"] not in case["pages"]:
                continue
            fact = {"page": row["page"], "id": row["id"], "satisfies_condition": row["qualifies"]}
            if row.get("y_fraction") is not None:
                fact["vertical_percent"] = round(100 * row["y_fraction"], 1)
            facts.append(fact)
        rules.append("Verified row attributes for visible candidate rows, including rows from any section. "
                     "The condition flag describes only the object's attributes. Establish each row's scope "
                     "from physical layout and headings. " + json.dumps(facts, ensure_ascii=False, separators=(",", ":")))
    header = (f"Question: {case['question']}\nThis PDF has {case['n_pages']} physical pages. "
              f"Some physical pages may be absent from the attached views.\n{COMMON}\n" + "\n".join(rules))
    parts = [{"type": "text", "text": header}]
    for image in case["images"]:
        raw = (ART / "images" / (image["sha256"] + ".png")).read_bytes()
        if digest(raw) != image["sha256"]:
            raise RuntimeError(f"Changed physical image for {case['id']}")
        parts.extend(({"type": "text", "text": f"Physical PDF page {image['page']}"},
                      {"type": "image_url", "image_url": {
                          "url": "data:image/png;base64," + base64.b64encode(raw).decode(), "detail": "high"}}))
    return encoded(plan["decode"] | {"seed": case["seed"], "messages": [{"role": "user", "content": parts}]})


def fetch(client, data):
    try:
        response = client.post(f"http://127.0.0.1:{PORT}/v1/chat/completions", content=data,
                               headers={"Content-Type": "application/json"})
    except httpx.HTTPError as error:
        return {"status": None, "transport": type(error).__name__}
    try:
        body = response.json()
    except ValueError:
        body = {"non_json_text": response.text[:10000]}
    return {"status": response.status_code, "body": body}


def execute(plan, plan_sha, case, arm, client=None):
    data = request(plan, case, arm)
    fingerprint = digest(data)
    path = ART / "wire" / case["id"] / f"{arm}.json.gz"
    if path.exists():
        wire = json.loads(gzip.decompress(path.read_bytes()))
        if (wire["request_sha256"], wire["plan_sha256"]) != (fingerprint, plan_sha):
            raise RuntimeError(f"Archived payload changed: {path}")
        return wire
    if client is None:
        raise FileNotFoundError(path)
    marker = path.with_suffix(".started")
    identity = {"request_sha256": fingerprint, "plan_sha256": plan_sha}
    if marker.exists():
        previous = json.loads(marker.read_bytes())
        if any(previous.get(k) != v for k, v in identity.items()):
            raise RuntimeError(f"Interrupted request does not match the frozen plan: {path}")
    else:
        write_atomic(marker, encoded(identity | {"time": time.time()}))
    attempts = []
    for number in range(3):
        recorded = path.with_suffix(f".attempt-{number + 1}.json")
        sent = path.with_suffix(f".attempt-{number + 1}.sent")
        if recorded.exists():
            attempt = json.loads(recorded.read_bytes())
        elif sent.exists():
            attempt = {"status": None, "transport": "InterruptedAttempt", "elapsed_seconds": None,
                       "started_unix": json.loads(sent.read_bytes())["started_unix"]}
            write_atomic(recorded, encoded(attempt))
        else:
            started = time.time()
            write_atomic(sent, encoded({"started_unix": started}))
            attempt = fetch(client, data)
            attempt.update(started_unix=started, elapsed_seconds=time.time() - started)
            write_atomic(recorded, encoded(attempt))
        attempts.append(attempt)
        if attempt["status"] not in (None, 502, 503, 504) or number == 2:
            break
        time.sleep(2 ** number)
    wire = {"id": case["id"], "arm": arm, "plan_sha256": plan_sha, "request_sha256": fingerprint,
            "image_sha256": [i["sha256"] for i in case["images"]], "attempts": attempts}
    write_atomic(path, gzip.compress(encoded(wire), mtime=0))
    return wire


def parsed(wire):
    attempt = wire["attempts"][-1]
    body = attempt.get("body") or {}
    result = {k: wire[k] for k in ("id", "arm", "request_sha256", "image_sha256")}
    unresolved = attempt["status"] in (None, 502, 503, 504)
    result.update(answer=None, scope_pages=None, included_ids=None, finish_reason=None,
                  status="transport" if unresolved else "http_error", usage=body.get("usage"),
                  http_status=attempt["status"], attempts=len(wire["attempts"]),
                  elapsed_seconds=sum(a["elapsed_seconds"] or 0 for a in wire["attempts"]))
    if attempt["status"] != 200:
        return result
    choices = body.get("choices") or [{}]
    choice = choices[0]
    result["finish_reason"] = choice.get("finish_reason")
    content = (choice.get("message") or {}).get("content") or ""
    try:
        obj = json.loads(content)
    except (ValueError, TypeError):
        obj = None
    if not isinstance(obj, dict):
        result["status"] = "length" if result["finish_reason"] == "length" else "invalid_json"
        return result
    if "count" not in obj or (obj["count"] is not None and (type(obj["count"]) is not int or obj["count"] < 0)):
        result["status"] = "invalid_answer"
        return result
    scope, ids = obj.get("scope_pages"), obj.get("included_ids")
    result["scope_pages"] = scope if isinstance(scope, list) and all(type(n) is int for n in scope) else None
    result["included_ids"] = ids if isinstance(ids, list) and all(isinstance(i, str) for i in ids) else None
    result["answer"] = obj["count"]
    result["status"] = "ok" if obj["count"] is not None else "abstain"
    return result


def scheduled(plan):
    cases = list(plan["cases"])
    random.Random(7900).shuffle(cases)
    for case in cases:
        arms = list(ARMS)
        random.Random(case["seed"]).shuffle(arms)
        for arm in arms:
            yield case, arm


def collect(plan, plan_sha, workers, live):
    expected = list(scheduled(plan))
    rows = []
    if live:
        with httpx.Client(timeout=httpx.Timeout(210.0, connect=5.0), trust_env=False) as client:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                jobs = [pool.submit(execute, plan, plan_sha, case, arm, client) for case, arm in expected]
                for job in as_completed(jobs):
                    row = parsed(job.result())
                    rows.append(row)
                    print(f"{len(rows)}/{len(expected)} {row['id']} {row['arm']} {row['status']}", flush=True)
    else:
        for case, arm in expected:
            rows.append(parsed(execute(plan, plan_sha, case, arm)))
    order = {name: i for i, name in enumerate(ARMS)}
    data = b"".join(encoded(row) + b"\n" for row in sorted(rows, key=lambda r: (r["id"], order[r["arm"]])))
    if RESULTS.exists() and RESULTS.read_bytes() != data:
        raise RuntimeError("Independent wire replay disagrees with settled results")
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
        else:
            plan, fingerprint = load_plan()
            collect(plan, fingerprint, args.workers, live=args.action == "run")


if __name__ == "__main__":
    main()
