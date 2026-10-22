"""Read-only audit of the two existing T028 page-summary production bundles.

No producer is executed, no summaries are repaired, and no API client is loaded.
Literal tag/template scans describe existing strings; they do not rejudge facts
or separately attribute the bundle's causal effect to one production setting.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ART = Path("/home/yzx/doct/artifacts")
OUT = ROOT / "research/results/T028/summary_bundle_provenance.json"
PATTERNS = ("[Main text content summary here]", "<table_summary>...</table_summary>",
            "[Summary of the main text content]")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def source(path, first, last=None):
    path = Path(path)
    last = last or first
    lines = path.read_text().splitlines()
    return dict(path=str(path.resolve()), sha256=sha(path), first_line=first, last_line=last,
                verbatim_lines=[dict(line=number, text=lines[number - 1]) for number in range(first, last + 1)])


def scan(root):
    counts = Counter()
    documents = []
    examples = {}
    for path in sorted(Path(root).glob("*.json")):
        payload = json.loads(path.read_text())
        doc_counts = Counter()
        for page, data in payload["pages"].items():
            text = data.get("summary", "") or ""
            flags = {"pages": True, "empty_pages": not text.strip(),
                     "exact_placeholder_pages": any(pattern in text for pattern in PATTERNS)}
            for tag in ("think", "scratchpad", "summary"):
                opened = text.lower().count(f"<{tag}>")
                closed = text.lower().count(f"</{tag}>")
                flags.update({f"{tag}_open_present": opened > 0, f"{tag}_close_present": closed > 0,
                              f"{tag}_opens_exceed_closes": opened > closed,
                              f"{tag}_closes_exceed_opens": closed > opened})
            for key, value in flags.items():
                counts[key] += int(value)
                doc_counts[key] += int(value)
                if value and ("exceed" in key or key == "exact_placeholder_pages"):
                    examples.setdefault(key, [])
                    if len(examples[key]) < 3:
                        examples[key].append(dict(path=str(path), page=page,
                                                  summary_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                                  head=text[:220], tail=text[-220:]))
        documents.append(dict(path=str(path), sha256=sha(path), counts=dict(doc_counts)))
    counts["documents"] = len(documents)
    counts["documents_with_placeholder"] = sum(document["counts"]["exact_placeholder_pages"] > 0 for document in documents)
    return dict(root=str(root), counts=dict(counts), documents=documents,
                inventory_sha256=hashlib.sha256(canonical([{key: document[key] for key in ("path", "sha256")} for document in documents])).hexdigest(),
                examples=examples)


def audit():
    official = ART / "SimpleDoc"
    local = ART / "DocMemo"
    s0producer = official / "preprocess/generate_summaries.py"
    s1producer = local / "preprocess/generate_summaries.py"
    s0shell, s1shell = ART / "run_sd_summaries.sh", ART / "gen_summaries.sh"
    s0prompt, s1prompt = official / "prompts/general_summary_prompt.txt", local / "prompts/general_summary_prompt.txt"
    previous = ROOT / "research/results/T022/provenance/resource_lineage.json"
    previous_record = json.loads(previous.read_text())
    original_hashes = {item["path"]: item["sha256"] for item in previous_record["historical_generation_evidence"]}
    for path in (s0producer, s1producer, s0shell, s1shell, s0prompt, s1prompt):
        assert sha(path) == original_hashes[str(path)], f"Historical producer resource changed: {path}"
    assert s0prompt.read_text().rstrip("\n") == s1prompt.read_text().rstrip("\n")
    resources = {
        "S0_official_reproduction": scan(official / "outputs/qwen35_9b/summaries"),
        "S1_local_DocMemo_produced": scan(ART / "mmlb/qwen35_9b/summaries"),
    }
    assert all(resource["counts"]["documents"] == 135 and resource["counts"]["pages"] == 6522 for resource in resources.values())
    observations = [
        dict(id="model_alias_and_nominal_budget", changed=False,
             conclusion="Both historical shells request docmemo-model at localhost:8000/v1, nominal150dpi and2048 output tokens. Historical context supports Qwen3.5-9B; per-page immutable weight identity is not established.",
             evidence=[source(s0shell, 8, 14), source(s1shell, 7, 9)]),
        dict(id="page_input_text", changed=True,
             conclusion="S0 shell does not request extract_text and its default isFalse, so this production path supplies the page image without appended PDF text. S1 reads each original PDF page and appends nonempty get_text() output to the prompt.",
             evidence=[source(s0shell, 4, 15), source(s0producer, 51, 53), source(s0producer, 181, 197), source(s1producer, 38, 44)]),
        dict(id="page_input_image_size", changed=True,
             conclusion="Both supply page PNG images. S1 render_page defaults to max_side1800 and rerenders at reduced dpi if exceeded; S0 renderer directly uses requested150dpi without this max_side rule. Historical actual page-image bytes are unavailable, so do not call production images identical.",
             evidence=[source(s1producer, 38, 39), source(local / "utils/pdf.py", 9, 27),
                       source(s0producer, 195, 197), source(official / "modules/step03_target_page_qa.py", 118, 127)]),
        dict(id="base_prompt", changed=False,
             conclusion="Base prompts have identical text except one trailing newline, ask for4–7 sentences for text pages and summary/table/figure/image tags. There is no unique local base summary prompt; actual S1 text differs because PDF text is appended.",
             evidence=[source(s0prompt, 13, 29), source(s1prompt, 13, 29)],
             exact_check=dict(equal_after_removing_trailing_newlines=True, S0_characters=len(s0prompt.read_text()), S1_characters=len(s1prompt.read_text()))),
        dict(id="sampling_and_native_thinking_request", changed=True,
             conclusion="Both producer codes request temperature0.1, top_p0.001 and repetition_penalty1.05. S1 explicitly sends enable_thinking=False; S0 extra_body does not specify that flag. Missing historical per-page wire prevents reconstructing the exact historical server-side native-thinking configuration.",
             evidence=[source(s0producer, 119, 125), source(s1producer, 61, 67)]),
        dict(id="response_retention", changed=True,
             conclusion="S0 retains the slice from the first literal<summary> through first literal</summary>, or the whole response when tags are absent. It does not parse analysis scope or choose the last final block. S1 retains response.choices[0].message.content unchanged as the saved summary.",
             evidence=[source(s0producer, 130, 150), source(s0producer, 210, 221), source(s1producer, 69, 72), source(s1producer, 103, 108)]),
        dict(id="client_cache_and_parallelism", changed=True,
             conclusion="S0 uses AG2 OpenAIWrapper with default cache_seed123 and8 workers in its shell. S1 uses direct OpenAI and4 workers in its shell. These are additional historical production settings; their individual effects and actual cache-hit/retry histories are unavailable.",
             evidence=[source(official / "utils/openai_helper.py", 13, 23), source(s0producer, 36, 37),
                       source(local / "utils/api.py", 12, 18), source(s0shell, 14, 15), source(s1shell, 9)]),
        dict(id="saved_reasoning_and_structure", changed=True,
             conclusion="Literal scans of the saved S0 strings find1387 pages with</think> and no<think>; S1 has neither think tag. Tag imbalance counts describe literal strings and may include quoted tags: they do not prove every imbalance is truncation or malformed intended XML. Full original responses are missing, so this scan cannot prove a correct later summary was discarded.",
             evidence=[dict(kind="reproducible_resource_scan", resources=list(resources), scan_source=str(Path(__file__).resolve()), scan_source_sha256=sha(__file__))]),
    ]
    limits = [
        "S is the existing summary-production/resource bundle, not summary length and not a separately identified OCR/PDF-text intervention.",
        "A controlled S effect cannot be allocated independently to PDF text, native thinking, response extraction, image resizing, cache/client settings or historical generation state.",
        "Both have the same model alias and supported historical model context; there is no per-page request ledger proving immutable model weights or exact historical server defaults.",
        "This script scans existing saved strings, not full original generation responses. Literal tag counts do not determine original reasoning boundaries or prove truncation.",
        "Template remnants and empty summaries are descriptive quality observations, not independent accuracy judgments or a proportion of the old36 net wins.",
        "The S1 zero count for these exact templates or think tags does not imply all S1 summaries are correct, complete or well formed.",
        "No producer is rerun, no original resource is repaired, no API or judge is called, and the fixed baseline is unchanged.",
    ]
    return dict(version="T028_existing_summary_bundle_provenance_v1", created_utc=datetime.now(timezone.utc).isoformat(),
                read_only_original_resources=True, new_model_calls=0, new_judge_calls=0,
                observations=observations, exact_template_patterns=list(PATTERNS), resources=resources,
                scanner=dict(path=str(Path(__file__).resolve()), sha256=sha(__file__),
                             command="python3 -m src.t028.summary_provenance",
                             algorithm="For each of135 JSON documents per resource and every saved page, count exact case-insensitive<type> and</type> occurrences; separately search the three case-sensitive template strings. Record page-level flags, per-document counts and content hashes."),
                historical_lineage_binding=dict(path=str(previous), sha256=sha(previous),
                                                all_six_original_shell_producer_prompt_hashes_match=True),
                limitations=limits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    result = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(dict(output=str(args.output), new_model_calls=0, new_judge_calls=0,
                          source_sha256=result["scanner"]["sha256"],
                          counts={name: resource["counts"] for name, resource in result["resources"].items()}), ensure_ascii=False))


if __name__ == "__main__":
    main()
