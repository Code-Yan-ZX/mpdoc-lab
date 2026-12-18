"""Run and replay paired document counting under a shared image budget."""

import argparse
import base64
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import httpx
import pymupdf

from src.t057.common import save, sha
from src.t053.runtime import listener_owned, process_start_ticks
from src.t078 import evidence
from src.t078.service import ART, CONFIG, OUT, PORT, ROOT


CACHE = ROOT / "data/MMLongBench/query_top_pages/top_pages_k30_full.json"
STAGES = ("direct", "extract", "reread")
ARMS = ("direct", "reread", "format_gate", "source_gate")
EXTRACT = """Build a visual inventory for this question. First infer the inclusive physical PDF page range needed for the question, using the document and question. For a question about a subsection, locate its actual start and end. If no narrower scope can be established, use the whole document. If a boundary is inside the document, quote an exact heading or short phrase visible on that boundary page. A document edge may have an empty quote. Using all relevant views, record every physical page you inspected in scope in checked_pages. Never list an unseen or unreadable page as checked.
Record each applicable object sighting separately, including its physical page and a short verbatim source phrase. Record genuine doubts as uncertain. For an object with a stable printed label (e.g. Figure 4 or a record ID), use the printed label as the key and identity named, reusing the same label when it is printed again for the same object. Use identity local with an unambiguous within-page key for separate unlabeled objects. Ignore out-of-scope items. Output only the JSON object illustrated below. These values are examples.
{"scope":{"first":1,"last":2,"start_quote":"","end_quote":"End of examples"},"checked_pages":[1,2],"objects":[{"page":1,"key":"Figure 1","identity":"named","status":"confirmed","quote":"Figure 1. Review categories"}]}"""


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode()


def read_json(path):
    return json.loads(path.read_bytes())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def folder(cohort):
    return OUT / cohort


def read_cases(cohort):
    path = OUT / f"{cohort}_cases.jsonl"
    return path, [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def prepare(cohort):
    dest = folder(cohort) / "plan.json"
    if dest.exists():
        return load_plan(cohort)
    source, cases = read_cases(cohort)
    cache_file = read_json(CACHE)
    cache = cache_file.get("entries", cache_file)
    cache = {k: v if isinstance(v, list) else v.get("top_pages", []) for k, v in cache.items()}
    entries = []
    image_dir = ART / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    for row in cases:
        pdf = Path(row["pdf"]).resolve(strict=True)
        pdf_hash = sha(pdf)
        if pdf_hash != row["pdf_sha256"]:
            raise ValueError(f"Wrong PDF hash for {row['id']}")
        with pymupdf.open(pdf) as doc:
            texts = [page.get_text(sort=True) for page in doc]
            pages, retrieval = evidence.choose_pages(row["question"], row["doc_id"], texts, cache)
            images = []
            for number in pages:
                page = doc[number - 1]
                scale = min(150 / 72, 1500 / max(page.rect.width, page.rect.height))
                pixmap = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=False)
                content = pixmap.tobytes("png")
                image_id = digest(content)
                staged = image_dir / (image_id + ".png")
                if not staged.exists():
                    staged.write_bytes(content)
                images.append({"page": number, "sha256": image_id, "pixel_area": pixmap.width * pixmap.height})
            entries.append({
                "id": row["id"], "pdf": str(pdf), "pdf_sha256": pdf_hash, "question": row["question"],
                "n_pages": len(doc), "images": images, "texts": {str(n): texts[n - 1] for n in pages},
                "retrieval": retrieval,
                "seed": int(digest(row.get("family", row["id"]).encode())[:7], 16),
            })
    if not entries or len({r["id"] for r in entries}) != len(entries):
        raise ValueError("Need distinct study identities")
    if cohort == "natural" and len({r["pdf_sha256"] for r in entries}) != len(entries):
        raise ValueError("Natural rows must come from distinct physical PDFs")
    save(dest, {
        "cohort": cohort, "dataset_sha256": sha(source), "visual_cache_sha256": sha(CACHE),
        "model": CONFIG["model_alias"], "page_budget": evidence.PAGE_BUDGET, "cases": entries,
        "sources": {str(p): sha(p) for p in (
            Path(__file__).resolve(), Path(evidence.__file__).resolve(),
            ROOT / "research/protocols/T078_count_evidence.md",
        )},
    })
    return load_plan(cohort)


def load_plan(cohort):
    path = folder(cohort) / "plan.json"
    plan = read_json(path)
    for path_name, fingerprint in plan["sources"].items():
        if sha(path_name) != fingerprint:
            raise RuntimeError(f"Frozen code changed: {path_name}")
    if sha(OUT / f"{cohort}_cases.jsonl") != plan["dataset_sha256"]:
        raise RuntimeError("Frozen data changed")
    return plan, sha(path)


def vision(case):
    parts = []
    for image in case["images"]:
        raw = (ART / "images" / (image["sha256"] + ".png")).read_bytes()
        if digest(raw) != image["sha256"]:
            raise RuntimeError("Archived PNG changed")
        uri = "data:image/png;base64," + base64.b64encode(raw).decode()
        parts.extend(({"type": "text", "text": f"Physical PDF page {image['page']}"},
                      {"type": "image_url", "image_url": {"url": uri, "detail": "high"}}))
    return parts


def payload(case, parts, stage, first=None):
    question = (f"Question: {case['question']}\n"
                f"The PDF has {case['n_pages']} physical pages. The selected pages below may be a subset.\n")
    if stage == "extract":
        prompt = EXTRACT
    elif stage == "reread":
        prompt = (f"Previous answer: {first if first is not None else 'unavailable'}. "
                  "Independently recheck the question scope, eligible objects, and duplicates in the images. "
                  'Return only JSON {"count": integer or null}.')
    else:
        prompt = ('Answer from the visual document. Pay attention to the requested scope and avoid '
                  'counting the same object twice. Return only JSON {"count": integer or null}.')
    return {"model": CONFIG["model_alias"], "messages": [{"role": "user", "content": [
        {"type": "text", "text": question + prompt}, *parts,
    ]}], "max_tokens": 4096 if stage != "direct" else 192,
        "temperature": 0, "seed": case["seed"], "chat_template_kwargs": {"enable_thinking": False}}


def reply_object(wire):
    response = wire.get("body", {})
    if wire.get("status") != 200 or not response.get("choices"):
        return {}, wire.get("error", "http_error")
    choice = response["choices"][0]
    finish = choice.get("finish_reason")
    if finish != "stop":
        return {}, finish
    content = choice.get("message", {}).get("content") or ""
    if content.startswith("```") and content.rstrip().endswith("```"):
        content = content.split("\n", 1)[-1].rstrip()[:-3].strip()
    try:
        parsed = json.loads(content)
    except ValueError:
        return {}, "invalid_json"
    return (parsed, "stop") if isinstance(parsed, dict) else ({}, "invalid_json")


def transact(client, cohort, case, stage, request, fingerprint, live):
    case_path = ART / "wire" / cohort / case["id"]
    case_path.mkdir(parents=True, exist_ok=True)
    loc = case_path / (stage + ".json.gz")
    request_bytes = encoded(request)
    request_sha = digest(request_bytes)
    if loc.exists():
        wire = json.loads(gzip.decompress(loc.read_bytes()))
        if wire["request_sha256"] != request_sha or wire["plan_sha256"] != fingerprint:
            raise RuntimeError(f"Frozen request differs: {loc}")
        return wire
    if not live:
        raise FileNotFoundError(loc)
    started = time.time()
    with loc.with_suffix(".started.json").open("xb") as marker:
        marker.write(encoded({"request_sha256": request_sha, "plan_sha256": fingerprint, "started_unix": started}))
        marker.flush()
        os.fsync(marker.fileno())
    try:
        result = client.post(f"http://127.0.0.1:{PORT}/v1/chat/completions",
                             content=request_bytes, headers={"Content-Type": "application/json"})
        wire = {"status": result.status_code, "body": result.json()}
    except (httpx.HTTPError, ValueError) as error:
        wire = {"error": type(error).__name__}
    wire.update(plan_sha256=fingerprint, request_sha256=request_sha, started_unix=started,
                finished_unix=time.time(), request_text=request["messages"][0]["content"][0]["text"])
    temp = loc.with_suffix(".tmp")
    temp.write_bytes(gzip.compress(encoded(wire), mtime=0))
    os.replace(temp, loc)
    return wire


def one_case(client, cohort, case, fingerprint, live):
    parts = vision(case)
    wires, objects, finishes = {}, {}, {}
    for stage in STAGES:
        first = evidence.count_value(objects.get("direct", {}).get("count"))
        request = payload(case, parts, stage, first)
        wires[stage] = transact(client, cohort, case, stage, request, fingerprint, live)
        objects[stage], finishes[stage] = reply_object(wires[stage])
    pages = [r["page"] for r in case["images"]]
    texts = {int(p): text for p, text in case["texts"].items()}
    checked = evidence.inspect_ledger(objects["extract"], case["question"], pages, texts, case["n_pages"])
    direct, recheck = [evidence.count_value(objects[stage].get("count")) for stage in ("direct", "reread")]
    answers = {"direct": direct, "reread": direct if recheck is None else recheck}
    for arm in ("format", "source"):
        candidate = checked[f"{arm}_count"]
        answers[f"{arm}_gate"] = direct if candidate is None else candidate
    usage = {s: (w.get("body", {}).get("usage") or {}).get("total_tokens") for s, w in wires.items()}
    if live:
        print(case["id"], "/".join(str(finishes[s]) for s in STAGES), flush=True)
    return {"id": case["id"], "pages": pages, "n_pages": case["n_pages"], "retrieval": case["retrieval"],
            "answers": answers, "ledger_check": checked, "ledger": objects["extract"],
            "finish": finishes, "usage": usage, "sent": {s: w.get("status") for s, w in wires.items()}}


def comparison(rows, arm, baseline):
    deltas = [int(r["correct"][arm]) - int(r["correct"][baseline]) for r in rows]
    wins, losses = deltas.count(1), deltas.count(-1)
    n = wins + losses
    p_value = min(1., 2 * sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n)
    grouped = defaultdict(list)
    for row, delta in zip(rows, deltas):
        grouped[row.get("family", row["id"])].append(delta)
    clusters = list(grouped.values())
    rng = random.Random(7812)
    samples = [rng.choices(clusters, k=len(clusters)) for _ in range(4000)]
    changes = sorted(sum(sum(cluster) for cluster in s) / sum(map(len, s)) for s in samples)
    return {"wins": wins, "losses": losses, "ties": len(rows) - n,
            "net": wins - losses, "bootstrap_95_pp": [100 * changes[100], 100 * changes[3899]],
            "mcnemar_p_natural_only": p_value if len(clusters) == len(rows) else None}


def summarize(cohort, results):
    _, frozen = read_cases(cohort)
    sources = {r["id"]: r for r in frozen}
    for row in results:
        s = sources[row["id"]]
        row["gold"] = s["answer"]
        row["dataset"] = s.get("dataset")
        row["correct"] = {k: count == s["answer"] for k, count in row["answers"].items()}
        if cohort == "perturbation":
            row.update(family=s["family"], variant=s["variant"])
            expected = s.get("expected_keys", list(s.get("source", {}).get("objects", [])))
            predicted = row["ledger_check"]["keys"]
            row["object_keys_correct"] = set(predicted) == {evidence.normalized(k) for k in expected}
            row["scope_correct"] = row["ledger_check"].get("scope") == s["source"]["scope_pages"]
            ground_pairs = {(evidence.normalized(key), page) for key, pages in s["source"]["objects"].items() for page in pages}
            predicted_pairs = {(evidence.normalized(obj["key"]), obj["page"]) for obj in row["ledger"]["objects"]
                               if obj["status"] == "confirmed"} if evidence.format_valid(row["ledger"]) else set()
            row["object_sightings_correct"] = predicted_pairs == ground_pairs
        if s.get("evidence_pages"):
            row["labeled_pages_covered"] = set(s["evidence_pages"]) <= set(row["pages"])
    score = {"complete": len(results), "expected": len(frozen), "correct": {}, "cost": {}}
    issue_counts = Counter()
    for arm in ARMS:
        vals, arms_cost = [], []
        for row in results:
            vals.append(row["correct"][arm])
            if arm.endswith("_gate"):
                candidate = row["ledger_check"][arm.replace("_gate", "_count")]
                arms_cost += [row["usage"]["extract"]]
                if candidate is None:
                    arms_cost += [row["usage"]["direct"]]
            else:
                arms_cost += [row["usage"]["direct"]]
                if arm == "reread":
                    arms_cost += [row["usage"]["reread"]]
        score["correct"][arm] = sum(vals)
        score["cost"][arm] = {"calls": len(arms_cost), "tokens": sum(t or 0 for t in arms_cost),
                              "unknown_usage": arms_cost.count(None)}
    score["paired"] = {f"{a}_vs_{b}": comparison(results, a, b) for a, b in (
        ("format_gate", "direct"), ("source_gate", "format_gate"), ("source_gate", "direct"),
        ("source_gate", "reread"))}
    score["accepted"] = {}
    for arm in ("format", "source"):
        accepted = [r for r in results if r["ledger_check"][arm + "_count"] is not None]
        score["accepted"][arm] = {"count": len(accepted), "correct": sum(r["correct"][arm + "_gate"] for r in accepted)}
    for row in results:
        issue_counts.update(row["ledger_check"]["issues"])
    score["source_issues"] = dict(issue_counts)
    score["http_status"] = {s: dict(Counter(str(r["sent"][s]) for r in results)) for s in STAGES}
    score["finish"] = {s: dict(Counter(str(r["finish"][s]) for r in results)) for s in STAGES}
    if cohort == "perturbation":
        families = defaultdict(dict)
        for row in results:
            families[row["family"]][row["variant"]] = row
        exact = {arm: sum(all(r["correct"][arm] for r in rows.values()) for rows in families.values()) for arm in ARMS}
        invariance = {arm: dict(Counter(
            variant for f in families.values() for variant in ("repeat", "new", "out_of_scope")
            if isinstance(f["base"]["answers"][arm], int) and f[variant]["answers"][arm]
            == f["base"]["answers"][arm] + int(variant == "new"))) for arm in ARMS}
        score["perturbation"] = {"families": len(families), "family_all_correct": exact,
                                 "expected_changes": invariance,
                                 "ledger_object_keys_exact": sum(r["object_keys_correct"] for r in results),
                                 "ledger_scope_exact": sum(r["scope_correct"] for r in results),
                                 "ledger_object_sightings_exact": sum(r["object_sightings_correct"] for r in results)}
    else:
        score["datasets"] = {d: {"n": sum(r["dataset"] == d for r in results),
                                     "correct": {a: sum(r["dataset"] == d and r["correct"][a] for r in results)
                                                 for a in ARMS}}
                             for d in sorted({r["dataset"] for r in results})}
    return score


def main():
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("action", choices=("prepare", "run", "audit"))
    arg.add_argument("cohort", choices=("natural", "perturbation"))
    arg.add_argument("--owner", default="reader")
    arg.add_argument("--jobs", type=int, default=4)
    args = arg.parse_args()
    if args.action == "prepare":
        plan, fingerprint = prepare(args.cohort)
        print(len(plan["cases"]), fingerprint)
        return
    plan, fingerprint = load_plan(args.cohort)
    live = args.action == "run"
    if live:
        ready = read_json(ART / "services" / args.owner / "server_ready.json")
        if (ready["config"] != CONFIG or not time.time() < ready["deadline_unix"]
                or process_start_ticks(ready["pid"]) != ready["proc_start_ticks"]
                or not listener_owned(ready["pid"], PORT)):
            raise RuntimeError("Service is outside the frozen reader lease")
        save(OUT / "services" / args.owner / "bound.json", {"plan_sha256": ready["plan_sha256"]})
    out = folder(args.cohort)
    with (ART / f"{args.cohort}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with httpx.Client(trust_env=False, timeout=360) as client, ThreadPoolExecutor(args.jobs) as pool:
            results = list(pool.map(lambda c: one_case(client, args.cohort, c, fingerprint, live), plan["cases"]))
        score = summarize(args.cohort, results)
        save(out / "results.json", results)
        save(out / "summary.json", score | {"plan_sha256": fingerprint})
    print(json.dumps(score, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
