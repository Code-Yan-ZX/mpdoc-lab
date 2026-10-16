"""CPU-only T015 context bound over every sample's frozen top-30 candidates.

No inference, resizing, model loading, image generation, or server mutation.
Existing PNG dimensions take precedence exactly as in the frozen runner. For
uncached pages, use MuPDF's 150 dpi transformed integer rectangle. Count the
actual QA chat template with the local tokenizer, then replace each image_pad
by the exact processor image-token count. The current tokenizer isolates each
digit, so page-ID token costs are additive and permit an exact top-k bound.

Example:
  CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 <mpdoc>/bin/python \
    scripts/t015_context_preflight.py
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import time

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def extract_resize(path: Path):
    tree = ast.parse(path.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "smart_resize")
    module = ast.Module(body=[function], type_ignores=[])
    scope = {"math": math}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), scope)
    return scope["smart_resize"]


def qa_suffix(path: Path) -> str:
    tree = ast.parse(path.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "generate_one")
    return "".join(ast.literal_eval(node.value) for node in ast.walk(function)
                   if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "prompt")


def preflight(args) -> dict:
    # Importing tokenizer/PDF libraries is CPU-only; do not initialize CUDA.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    import pymupdf as fitz
    import transformers
    from transformers import AutoTokenizer

    started = time.time()
    package = Path(transformers.__file__).parent
    resize_path = package / "models/qwen2_vl/image_processing_qwen2_vl.py"
    smart_resize = extract_resize(resize_path)
    configuration = json.loads((args.model / "config.json").read_text())
    processor = json.loads((args.model / "preprocessor_config.json").read_text())
    patch, merge = processor["patch_size"], processor["merge_size"]
    factor = patch * merge
    min_pixels, max_pixels = processor["size"]["shortest_edge"], processor["size"]["longest_edge"]
    native = configuration["text_config"]["max_position_embeddings"]
    if (patch != configuration["vision_config"]["patch_size"]
            or merge != configuration["vision_config"]["spatial_merge_size"]):
        raise ValueError("Processor and vision encoder patch/merge parameters disagree")
    tokenizer_json = json.loads((args.model / "tokenizer.json").read_text())
    regexes = [item.get("pattern", {}).get("Regex", "")
               for item in tokenizer_json["pre_tokenizer"].get("pretokenizers", [])]
    if tokenizer_json["model"]["type"] != "BPE" or not any("|\\p{N}|" in regex for regex in regexes):
        raise ValueError("Exact page-ID optimization requires the audited isolated-digit tokenizer; do not silently approximate")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True, trust_remote_code=True)
    for digit in "0123456789":
        if len(tokenizer.encode(digit, add_special_tokens=False)) != 1:
            raise ValueError("Page digit is not exactly one tokenizer token")
    samples = json.loads(args.samples.read_text())
    entries = json.loads(args.top_pages.read_text())["entries"]
    by_dq = {(entry["doc_id"], " ".join(entry["question"].split())): entry for entry in entries.values()}
    by_document = {}
    for entry in entries.values():
        by_document.setdefault(entry["doc_id"], set()).update(int(p) for p in entry["top_pages"][:30] if str(p).isdigit())
    qa_template = args.qa_prompt.read_text()
    suffix = qa_suffix(args.runner)

    def prompt_length(question: str, pages: list[int]) -> int:
        prompt = qa_template.format(QUESTION=question, DOCUMENT_SUMMARY="",
                    RETRIEVED_PAGE_NUMBERS=", ".join(map(str, pages)), PAGE_TEXT="") + suffix
        content = [{"type": "text", "text": prompt}]
        for page in pages:
            content += [{"type": "text", "text": f"PDF PAGE {page} (use this ID for citations):"}, {"type": "image"}]
        rendered = tokenizer.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)
        # Recent Transformers returns BatchEncoding from tokenize=True; using
        # a rendered string avoids confusing len(dict) with token count.
        if not isinstance(rendered, str) or rendered.count("<|image_pad|>") != len(pages):
            raise ValueError("Chat template did not render exactly one placeholder per image")
        count = len(tokenizer.encode(rendered, add_special_tokens=False))
        if count < 100:
            raise ValueError("Implausible QA token count; inspect tokenizer/template interface")
        return count

    page_records, pdf_records, dimension_mismatches = {}, [], []
    cached_pages = 0
    for number, doc_id in enumerate(sorted({sample["doc_id"] for sample in samples}), 1):
        filename = args.documents / doc_id
        with fitz.open(str(filename)) as document:
            pdf_records.append({"doc_id": doc_id, "pages": document.page_count, "bytes": filename.stat().st_size})
            for page_id in sorted(by_document.get(doc_id, set())):
                if not 1 <= page_id <= document.page_count:
                    continue
                bounds = (document[page_id - 1].rect * fitz.Matrix(150 / 72, 150 / 72)).irect
                width, height = bounds.width, bounds.height
                source = "pdf_rect_at_150dpi"
                image = args.pagecache / Path(doc_id).stem / f"page_{page_id:04d}.png"
                if image.exists():
                    with image.open("rb") as handle:
                        header = handle.read(24)
                    if header[:8] != b"\x89PNG\r\n\x1a\n" or header[12:16] != b"IHDR":
                        raise ValueError(f"Invalid cached PNG: {image}")
                    cached_width, cached_height = struct.unpack(">II", header[16:24])
                    if (cached_width, cached_height) != (width, height):
                        dimension_mismatches.append({"doc_id": doc_id, "page": page_id,
                            "pdf_size": [width, height], "cache_size": [cached_width, cached_height]})
                    width, height, source = cached_width, cached_height, "existing_png_ihdr"
                    cached_pages += 1
                resized_h, resized_w = smart_resize(height=height, width=width, factor=factor,
                                                   min_pixels=min_pixels, max_pixels=max_pixels)
                tokens = resized_h * resized_w // (factor * factor)
                page_records[doc_id, page_id] = {"doc_id": doc_id, "page": page_id, "width": width, "height": height,
                    "resized_height": resized_h, "resized_width": resized_w, "vision_tokens": tokens,
                    "dimension_source": source}
        if number % 15 == 0:
            print(json.dumps({"event": "geometry_progress", "documents": number,
                  "candidate_pages": len(page_records), "seconds": round(time.time() - started, 1)}), flush=True)

    rows = []
    for index, sample in enumerate(samples):
        entry = by_dq.get((sample["doc_id"], " ".join(sample["question"].split())))
        if entry is None:
            raise ValueError(f"No candidate cache match for benchmark sample {index}")
        doc_id = sample["doc_id"]
        candidates = list(dict.fromkeys(int(p) for p in entry["top_pages"]
                         if str(p).isdigit() and (doc_id, int(p)) in page_records))[:30]
        if len(candidates) < 9:
            raise ValueError(f"Less than nine valid candidates for sample {index}; page schedule needs explicit handling")
        # Every page ID appears twice in the QA text: retrieved_pages and the
        # PDF PAGE label. Digits are isolated tokens, independent of ordering.
        def score(page):
            return page_records[doc_id, page]["vision_tokens"] + 2 * len(str(page))
        any_pages = sorted(sorted(candidates, key=score, reverse=True)[:9])
        legal_pages = sorted(candidates[:5] + sorted(candidates[5:], key=score, reverse=True)[:4])
        first_pages = sorted(candidates[:5])
        bounds = {}
        for label, pages in (("any9", any_pages), ("fixed5_plus_any4", legal_pages), ("initial5", first_pages)):
            placeholder_tokens = prompt_length(sample["question"], pages)
            visual = sum(page_records[doc_id, page]["vision_tokens"] for page in pages)
            non_image_tokens = placeholder_tokens - len(pages)
            # Verify the additive page-ID argument independently for each
            # sample using another valid 9-page set with a different ranking.
            if label == "any9":
                reference = sorted(candidates[-9:])
                expected_difference = 2 * (sum(len(str(p)) for p in pages) - sum(len(str(p)) for p in reference))
                if placeholder_tokens - prompt_length(sample["question"], reference) != expected_difference:
                    raise ValueError(f"Page-ID token additivity failed for sample {index}")
            bounds[label] = {"pages": pages, "vision_tokens": visual,
                             "qa_non_image_tokens_including_wrappers": non_image_tokens,
                             "input_tokens": visual + non_image_tokens,
                             "input_plus_output_tokens": visual + non_image_tokens + args.output_tokens}
        rows.append({"sample_id": f"mmlb-{index:04d}", "doc_id": doc_id, "candidate_count": len(candidates), **bounds})
        if (index + 1) % 200 == 0:
            print(json.dumps({"event": "tokenization_progress", "samples": index + 1,
                              "seconds": round(time.time() - started, 1)}), flush=True)
    worst = max(rows, key=lambda row: row["any9"]["input_plus_output_tokens"])
    required = worst["any9"]["input_plus_output_tokens"]
    selected_capacity = next((limit for limit in (32768, 65536, 131072, 262144) if limit >= required and limit <= native), None)
    observed_checks, observed_sources = {}, {}
    if args.traces_dir.exists():
        for trace_path in sorted(args.traces_dir.glob("*_traces.jsonl")):
            content = trace_path.read_text()
            if content and not content.endswith("\n"):
                raise ValueError(f"Trace writer may be active/truncated; cross-check only completed files: {trace_path}")
            observed_sources[str(trace_path)] = digest(trace_path)
            for line in content.splitlines():
                trace = json.loads(line)
                if trace.get("error"):
                    continue
                for state in trace.get("rounds", []):
                    call = state["qa"]
                    key = call.get("cache_key") or hashlib.sha256(json.dumps([call["prompt"], call["pages"]]).encode()).hexdigest()
                    if key in observed_checks:
                        continue
                    # Reconstruct from the actual stored prompt; assert that
                    # this agrees with the frozen runner's formatting too.
                    pages = call["pages"]
                    predicted = prompt_length(trace["question"], pages) - len(pages) + sum(
                        page_records[trace["doc_id"], page]["vision_tokens"] for page in pages)
                    expected_prompt = qa_template.format(QUESTION=trace["question"], DOCUMENT_SUMMARY="",
                        RETRIEVED_PAGE_NUMBERS=", ".join(map(str, pages)), PAGE_TEXT="") + suffix
                    if call["prompt"] != expected_prompt:
                        raise ValueError(f"Stored QA prompt differs from the frozen runner: {trace_path}/{trace['sample_id']}")
                    actual = call["usage"]["prompt_tokens"]
                    observed_checks[key] = {"sample_id": trace["sample_id"], "round": state["round"],
                        "predicted_input_tokens": predicted, "recorded_vllm_input_tokens": actual,
                        "difference": actual - predicted}
                    if actual != predicted:
                        raise ValueError(f"Tokenizer/API input count differs: {trace['sample_id']}/{state['round']}: {actual} != {predicted}")
    sources = [args.model / name for name in ("config.json", "preprocessor_config.json", "tokenizer.json",
               "tokenizer_config.json", "chat_template.jinja")]
    sources += [resize_path, package.parent / "vllm/model_executor/models/qwen3_vl.py",
                package.parent / "vllm/model_executor/models/qwen3_5.py", args.runner, args.qa_prompt,
                args.samples, args.top_pages, Path(__file__).resolve()]
    return {"status": "complete", "method": "CPU dimensions + installed processor smart_resize + local tokenizer/chat template; no inference",
            "model_native_context": native, "processor": {"patch_size": patch, "merge_size": merge,
            "factor": factor, "min_pixels": min_pixels, "max_pixels": max_pixels,
            "single_image_theoretical_tokens": max_pixels // (factor * factor),
            "nine_image_theoretical_tokens": 9 * max_pixels // (factor * factor)},
            "coverage": {"samples": len(rows), "benchmark_samples": len(samples), "documents": len(pdf_records),
            "candidate_pages": len(page_records), "cached_png_dimensions_checked": cached_pages,
            "cache_vs_pdf_dimension_mismatches": dimension_mismatches},
            "qa_output_budget": args.output_tokens,
            "page_id_token_proof": "The installed tokenizer regex isolates each digit; each ID appears twice. Maximize visual_tokens+2*digit_count; verified against a second nine-page set for every question.",
            "recommended_max_model_len": selected_capacity,
            "maximum_any9": worst, "maximum_legal9": max(rows, key=lambda row: row["fixed5_plus_any4"]["input_plus_output_tokens"]),
            "maximum_qa_non_image_tokens": max(row["any9"]["qa_non_image_tokens_including_wrappers"] for row in rows),
            "capacity_checks": {str(limit): {label: sum(row[label]["input_plus_output_tokens"] > limit for row in rows)
                for label in ("any9", "fixed5_plus_any4", "initial5")} for limit in (32768, 65536, 131072, 262144)},
            "source_sha256": {str(path): digest(path) for path in sources},
            "candidate_geometry_sha256": hashlib.sha256(json.dumps(list(page_records.values()), sort_keys=True).encode()).hexdigest(),
            "recorded_usage_crosscheck": {"unique_requests": len(observed_checks),
                "all_exact": bool(observed_checks) and all(check["difference"] == 0 for check in observed_checks.values()),
                "trace_sha256": observed_sources, "requests": list(observed_checks.values())},
            "documents": pdf_records, "candidate_page_geometry": list(page_records.values()), "samples": rows,
            "limitations": ["This is a bound for the frozen benchmark candidate pool and current PNG/PDF geometry, not every image permitted by the model.",
                "API transport agreement is checked only on completed recorded requests; model/processor/template changes require a new preflight.",
                "The report does not prove GPU KV-cache capacity or throughput; the recovered server must initialize and pass a local request probe."],
            "seconds": round(time.time() - started, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("/home/yzx/doct/artifacts/models/Qwen3.5-9B"))
    parser.add_argument("--samples", type=Path, default=ROOT / "data/MMLongBench/samples.json")
    parser.add_argument("--top-pages", type=Path, default=ROOT / "data/MMLongBench/query_top_pages/top_pages_k30_full.json")
    parser.add_argument("--documents", type=Path, default=ROOT / "data/MMLongBench/documents")
    parser.add_argument("--pagecache", type=Path, default=Path("/home/yzx/doct/artifacts/pagecache/dpi150"))
    parser.add_argument("--qa-prompt", type=Path, default=ROOT / "prompts/doc_qa_prompt.txt")
    parser.add_argument("--runner", type=Path, default=ROOT / "src/t015/run_t015.py")
    parser.add_argument("--output-tokens", type=int, default=2048)
    parser.add_argument("--traces-dir", type=Path, default=ROOT / "research/results/T015")
    parser.add_argument("--output", type=Path, default=ROOT / "research/results/T015/context_recovery/context_preflight.json")
    args = parser.parse_args()
    result = preflight(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"event": "done", "output": str(args.output), "samples": result["coverage"]["samples"],
          "required_context": result["maximum_any9"]["any9"]["input_plus_output_tokens"],
          "recommended_max_model_len": result["recommended_max_model_len"]}), flush=True)


if __name__ == "__main__":
    main()
