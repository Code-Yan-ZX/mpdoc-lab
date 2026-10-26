"""Prepare T042 from frozen T029 QA requests; CPU-only, no model or judge calls.

Selection uses public question identities and physical PDF hashes only.  Historical
answers and scores never participate in selection or in model-visible output.
Run with the mpdoc environment (Pillow and PyMuPDF are required).
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
import gzip
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "research/results/T042"
ART = Path("/home/yzx/doct/artifacts/T042/data")
CONTRACT = ROOT / "research/baselines/sd_docmemo_summary_v1.json"
RESULTS = ROOT / "research/results/T029_r2/arms/r1/s1c0p0/results.jsonl"
REQUESTS = ROOT / "research/results/T029_r2/arms/r1/s1c0p0/requests.jsonl"
COHORT = ROOT / "research/results/T029/cohort.jsonl"
PDF_AUDIT = ROOT / "research/results/T022/provenance/pdf_resource_audit.json"
SELECTION_SEED = 42001
TOTAL = 50
INTERFACE = 2


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode()


def sha_bytes(body):
    return hashlib.sha256(body).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open() as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def need(condition, explanation):
    if not condition:
        raise RuntimeError(explanation)


def save_once(path, body):
    """Never overwrite a frozen artifact with changed bytes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        need(path.read_bytes() == body, f"Existing artifact differs: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(body)
    return sha_bytes(body)


def save_json(path, value):
    return save_once(path, canonical(value) + b"\n")


def save_jsonl(path, values):
    return save_once(path, b"".join(canonical(value) + b"\n" for value in values))


def protection():
    contract = read_json(CONTRACT)
    need(contract["baseline_id"] == "sd_docmemo_summary_v1", "Wrong baseline")
    need(len(contract["assets"]) == 22, "Expected the frozen 22 baseline assets")
    assets = []
    for asset in contract["assets"]:
        path = ROOT / asset["path"]
        actual = sha(path)
        need(actual == asset["sha256"], f"Protected baseline asset changed: {path}")
        need(path.stat().st_size == asset["bytes"], f"Protected asset size changed: {path}")
        assets.append(dict(path=str(path), sha256=actual, bytes=path.stat().st_size))
    return dict(schema="T042_baseline_protection_v1", contract_path=str(CONTRACT),
                contract_sha256=sha(CONTRACT), assets=assets, verified_assets=len(assets))


def selection(output):
    """Freeze IDs before reading analysis labels or individual QA outputs."""
    audit = read_json(PDF_AUDIT)
    files = {row["file"]: row for row in audit["files"]}
    bad_docs = set(audit["hash_mismatch_files"]) | set(audit["size_mismatch_files"])
    # Extract only the allowed public/trace metadata, never predictions or scores.
    public = [dict(sample_id=r["sample_id"], dataset_index=r["dataset_index"],
                   input=r["input"], pages_for_qa=r["pages_for_qa"],
                   source_trace_path=r["trace_path"], source_trace_sha256=r["trace_sha256"],
                   seed=r["seed"], qa_calls=r["stage_calls"]["qa"])
              for r in rows(RESULTS)]
    need(len(public) == len({r["sample_id"] for r in public}) == 1091,
         "Expected all 1091 historical identities")
    for r in public:
        r["selection_hash"] = sha_bytes(f"{SELECTION_SEED}:{r['sample_id']}".encode())
    ordered = sorted(public, key=lambda r: (r["selection_hash"], r["sample_id"]))
    selected, decisions, seen = [], [], set()
    for rank, row in enumerate(ordered):
        doc = row["input"]["doc_id"]
        f = files[doc]
        reason = ("excluded_known_pdf_identity_anomaly" if doc in bad_docs else
                  "duplicate_physical_pdf" if f["sha256"] in seen else
                  "after_fixed_first50" if len(selected) >= TOTAL else "selected")
        decisions.append(dict(sample_id=row["sample_id"], rank=rank,
                              selection_hash=row["selection_hash"], doc_id=doc,
                              pdf_sha256=f["sha256"], decision=reason))
        if reason != "selected":
            continue
        seen.add(f["sha256"])
        row.update(selection_rank=len(selected),
                   split="interface" if len(selected) < INTERFACE else "formal",
                   pdf_path=f["real_path"], pdf_sha256=f["sha256"], total_pages=f["pages"])
        selected.append(row)
    need(len(selected) == TOTAL and len(seen) == TOTAL, "Need 50 physical PDFs")
    # This is a post-selection availability gate, never a replacement criterion.
    need(all(r["qa_calls"] == 1 for r in selected),
         "Selected case lacks historical QA; stop and disclose without replacement")
    for row in selected:
        need(sha(row["pdf_path"]) == row["pdf_sha256"], "PDF differs from identity audit")
    save_jsonl(output / "selection_candidates.jsonl", decisions)
    save_jsonl(output / "selection.jsonl", selected)
    receipt = dict(schema="T042_selection_v1", seed=SELECTION_SEED,
                   ordering="ascending sha256(UTF8('42001:' + sample_id)); sample_id tie-break",
                   deduplication="physical PDF SHA256; one original question per PDF",
                   split_rule="first 2 unique PDFs interface; next 48 formal",
                   excluded_doc_ids=sorted(bad_docs), excluded_original_questions=sum(
                       r["input"]["doc_id"] in bad_docs for r in public),
                   excluded_physical_pdf_sha256=sorted({files[d]["sha256"] for d in bad_docs}),
                   selected_ids=[r["sample_id"] for r in selected],
                   counts=dict(interface=INTERFACE, formal=TOTAL-INTERFACE, physical_pdfs=TOTAL),
                   selected_page_count_distribution=dict(sorted(Counter(
                       len(r["pages_for_qa"]) for r in selected).items())),
                   page_selection="entire historical ordered pages_for_qa; no cap or replacement",
                   selection_uses_ground_truth=False, selection_uses_old_scores=False,
                   selection_uses_evidence_coverage=False, selection_uses_old_predictions=False,
                   prior_exposure="MMLongBench previously used in T029; development pilot, not independent confirmation",
                   source_bindings={str(p): sha(p) for p in (RESULTS, PDF_AUDIT)},
                   selection_sha256=sha(output / "selection.jsonl"),
                   candidates_sha256=sha(output / "selection_candidates.jsonl"))
    save_json(output / "selection_freeze.json", receipt)
    return selected


def block(text, tag):
    found = re.findall(r"<" + tag + r">(.*?)</" + tag + r">", text, flags=re.S)
    need(len(found) == 1, f"Expected one {tag} input block")
    return found[0].strip()


def prepare(output=OUT, artifact=ART):
    from PIL import Image
    import pymupdf

    output, artifact = Path(output).resolve(), Path(artifact).resolve()
    before = protection()
    save_json(output / "data_baseline_protection.json", before)
    selected = selection(output)
    by_id = {r["sample_id"]: r for r in selected}
    requests = {}
    for request in rows(REQUESTS):
        sid = request["sample_id"]
        if sid in by_id and request["stage"] == "qa" and request["event"] == "end":
            need(sid not in requests, f"Multiple QA ends for {sid}")
            need(request["arm"] == "s1c0p0" and request["replica"] == 1,
                 "Wrong source arm or replica")
            requests[sid] = request
    need(set(requests) == set(by_id), "Missing selected QA request; do not replace sample")
    cases, image_audit, bindings = [], [], {}
    for selected_row in selected:
        sid = selected_row["sample_id"]
        trace_path = Path(selected_row["source_trace_path"])
        need(sha(trace_path) == selected_row["source_trace_sha256"], f"Trace changed: {sid}")
        trace = read_json(trace_path)
        req = requests[sid]
        wire = req["request_wire"]
        need(sha(wire["path"]) == wire["stored_sha256"], f"Stored QA wire changed: {sid}")
        body = gzip.decompress(Path(wire["path"]).read_bytes())
        need(sha_bytes(body) == wire["sha256"] == req["request_sha256"], "QA wire hash differs")
        payload = json.loads(body)
        need(payload["max_tokens"] == 16384 and payload["seed"] == selected_row["seed"] and
             payload["temperature"] == 0.1 and payload["top_p"] == 0.001 and
             payload["chat_template_kwargs"]["enable_thinking"] is False,
             f"Frozen QA generation settings differ: {sid}")
        need(trace["input"] == selected_row["input"], "Trace question identity differs")
        pages = selected_row["pages_for_qa"]
        need(pages == trace["pages_for_qa"] and len(set(pages)) == len(pages), "Page list differs")
        qa_images = [r for r in trace["trace"] if r["event"] == "qa_images"]
        qa_input = [r for r in trace["trace"] if r["event"] == "qa_input"]
        need(len(qa_images) == len(qa_input) == 1, "Need one physical-image trace and QA input")
        image_trace = qa_images[0]
        need(pages == image_trace["image_physical_pages"] == qa_input[0]["image_physical_pages"]
             == qa_input[0]["pages_for_qa"], f"Historical page/image alignment differs: {sid}")
        need(image_trace["image_dpi"] == 150, "Unexpected historical DPI")
        need(len(payload["messages"]) == 1 and payload["messages"][0]["role"] == "user",
             "Expected original one-user-message QA payload")
        parts = payload["messages"][0]["content"]
        need(isinstance(parts, list) and parts[0]["type"] == "text", "Unexpected QA message shape")
        prompt = parts[0]["text"]
        need(block(prompt, "question") == selected_row["input"]["question"].strip(), "Question changed")
        need(block(prompt, "document_summary") == trace["document_summary"].strip(), "Summary changed")
        prompt_pages = [int(x.strip()) for x in block(prompt, "retrieved_pages").split(",")]
        need(prompt_pages == pages, f"Prompt labels differ from physical image order: {sid}")
        image_parts = [p for p in parts if p["type"] == "image_url"]
        need(len(parts) == 1 + len(pages) and len(image_parts) == len(pages) ==
             len(req["images"]) == len(req["image_provenance"]) == len(image_trace["image_sha256"]),
             "Image/page counts differ")
        images = []
        with pymupdf.open(selected_row["pdf_path"]) as pdf:
            need(len(pdf) == selected_row["total_pages"], "PDF page count changed")
            for i, (page, part) in enumerate(zip(pages, image_parts)):
                need(type(page) is int and 1 <= page <= len(pdf), "Invalid physical page")
                url = part["image_url"]["url"]
                need(url.startswith("data:image/png;base64,"), "Expected original canonical PNG")
                png = base64.b64decode(url.split(",", 1)[1], validate=True)
                prov = req["image_provenance"][i]
                png_hash = sha_bytes(png)
                need(png_hash == prov["canonical_png_sha256"] == req["images"][i]["sha256"],
                     "PNG hash differs from original request")
                need(prov["original_png_sha256"] == image_trace["image_sha256"][i],
                     "Canonical image cannot be linked to trace physical page")
                with Image.open(BytesIO(png)) as image:
                    rgb = image.convert("RGB")
                    width, height = rgb.size
                    pixel_hash = sha_bytes(rgb.tobytes())
                need((width, height) == (prov["width"], prov["height"]) and
                     pixel_hash == prov["decoded_rgb_sha256"], "Decoded image pixels changed")
                # An independent source render verifies the semantic page-to-image
                # binding, not merely agreement between historical metadata fields.
                pix = pdf[page-1].get_pixmap(dpi=150, colorspace=pymupdf.csRGB, alpha=False)
                need((pix.width, pix.height) == (width, height) and sha_bytes(pix.samples) == pixel_hash,
                     f"Original PDF rendering differs from wire image: {sid}, page {page}")
                image_path = artifact / "images" / selected_row["pdf_sha256"] / f"page-{page:04d}-{png_hash}.png"
                save_once(image_path, png)
                bindings[str(image_path)] = png_hash
                images.append(dict(page=page, path=str(image_path), sha256=png_hash,
                                   width=width, height=height, decoded_rgb_sha256=pixel_hash))
                image_audit.append(dict(sample_id=sid, position=i, page=page,
                    pdf_sha256=selected_row["pdf_sha256"], png_sha256=png_hash,
                    original_png_sha256=prov["original_png_sha256"], decoded_rgb_sha256=pixel_hash,
                    original_pdf_render_pixels_match=True))
        payload_path = artifact / "source_qa_payloads" / (sid + ".json")
        save_once(payload_path, body)
        bindings[str(payload_path)] = sha_bytes(body)
        bindings[str(trace_path)] = selected_row["source_trace_sha256"]
        bindings[wire["path"]] = wire["stored_sha256"]
        bindings[selected_row["pdf_path"]] = selected_row["pdf_sha256"]
        cases.append(dict(sample_id=sid, dataset_index=selected_row["dataset_index"],
                          split=selected_row["split"], selection_rank=selected_row["selection_rank"],
                          pdf_sha256=selected_row["pdf_sha256"], pdf_path=selected_row["pdf_path"],
                          total_pages=selected_row["total_pages"], input=selected_row["input"],
                          pages_for_qa=pages, images=images, document_summary=trace["document_summary"],
                          source_qa_payload_path=str(payload_path), source_qa_payload_sha256=sha_bytes(body),
                          source_qa_request_id=req["physical_request_id"],
                          source_trace_path=str(trace_path), source_trace_sha256=selected_row["source_trace_sha256"],
                          seed=selected_row["seed"]))
        print(json.dumps(dict(prepared=sid, split=selected_row["split"], pages=len(images)), ensure_ascii=False), flush=True)
    save_jsonl(output / "cases.jsonl", cases)
    save_jsonl(output / "data_image_mapping.jsonl", image_audit)
    # Read labels only after fixed selection and model-visible preparation finish.
    cohort = {r["sample_id"]: r for r in rows(COHORT) if r["sample_id"] in by_id}
    analysis = []
    for case in cases:
        old = cohort[case["sample_id"]]
        need(old["input"] == case["input"], "Analysis identity differs")
        analysis.append(dict(sample_id=case["sample_id"], dataset_index=case["dataset_index"],
                             split=case["split"], pdf_sha256=case["pdf_sha256"],
                             analysis_input=old["analysis_input"], group=old["group"]))
    save_jsonl(output / "analysis_cases.jsonl", analysis)
    for p in (CONTRACT, RESULTS, REQUESTS, COHORT, PDF_AUDIT, Path(__file__).resolve()):
        bindings[str(p)] = sha(p)
    after = protection()
    need(before == after, "Protected baseline assets changed during preparation")
    summary = dict(schema="T042_data_receipt_v1", status="PASS", cases=len(cases),
        splits=dict(Counter(c["split"] for c in cases)), physical_pdfs=len({c["pdf_sha256"] for c in cases}),
        images=len(image_audit), max_images=max(len(c["images"]) for c in cases),
        page_count_distribution=dict(sorted(Counter(len(c["images"]) for c in cases).items())),
        case_ids_by_split={s:[c["sample_id"] for c in cases if c["split"] == s] for s in ("interface", "formal")},
        baseline_asset_hashes_verified=22, baseline_before_after_equal=True,
        full_qa_payload_bytes_preserved=True, image_order_preserved=True,
        independently_rendered_pdf_pages_pixel_identical=len(image_audit),
        labels_only_in_analysis_cases=True, new_generation_calls=0, new_judge_calls=0,
        bindings=bindings, output_bindings={p.name:sha(p) for p in (
            output/"selection_candidates.jsonl", output/"selection.jsonl", output/"selection_freeze.json",
            output/"cases.jsonl", output/"analysis_cases.jsonl", output/"data_image_mapping.jsonl",
            output/"data_baseline_protection.json")})
    save_json(output / "data_receipt.json", summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in ("bindings", "output_bindings", "case_ids_by_split")}, ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--artifact", type=Path, default=ART)
    args = parser.parse_args()
    prepare(args.output, args.artifact)


if __name__ == "__main__":
    main()
