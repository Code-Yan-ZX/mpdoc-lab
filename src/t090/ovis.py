"""Official OvisOCR3 reconstruction plus a deterministic target-cell reader."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, perf_counter, sleep

from bs4 import BeautifulSoup
import httpx
import pymupdf

from src.t083 import comparators
from src.t087 import binding, evidence


ROOT = Path("research/results/T090")
PREVIOUS = Path("research/results/T089")
ART = Path("/home/yzx/doct/artifacts/T090/ovis")
PORT = 8086
PAGES_PER_DOCUMENT = 4
SEED = "t090-ovis-common-four-pages-20261203"
URL = f"http://127.0.0.1:{PORT}/v1/chat/completions"


def prepare():
    dataset = PREVIOUS / "cohort_remainder"
    public = binding.keyed(binding.read_rows(dataset / "cohort_input.jsonl"))
    read_strata = {row["id"]: row["stratum"] for row in binding.read_rows(dataset / "cohort_reference.jsonl")}
    located = {row["id"]: row["arms"]["native_caption"]["case"]["row"]
               for row in binding.read_rows(PREVIOUS / "full_remainder/predictions.jsonl")}
    selected = []
    for name in ("missing_header", "repeated_header"):
        compatible = [row for key, row in public.items() if read_strata[key] == name and located[key]]
        compatible.sort(key=lambda row: hashlib.sha256(f"{SEED}|{row['id']}".encode()).digest())
        for row in compatible[:12]:
            anchor = located[row["id"]]["page"]
            with pymupdf.open(row["pdf"]) as pdf:
                start, end = max(1, anchor - 2), min(len(pdf), anchor + 1)
            selected.append(row | {"anchor_page": anchor, "pages": list(range(start, end + 1))})
    if len(selected) != 24:
        raise ValueError("Expected twelve per stratum")
    binding.write_rows(ROOT / "ovis_cohort.jsonl", selected)
    binding.write_json(ROOT / "ovis_protocol.json", {
        "sample": "12+12 IDs seeded before Ovis or T090 comparisons, conditioned on an automatic row",
        "source_sha256": binding.digest(ROOT / "ovis_cohort.jsonl"), "seed": SEED,
        "page_window": "automatically selected row page minus 2 through plus 1, clipped to document",
        "max_pages_per_pdf": PAGES_PER_DOCUMENT, "render_dpi": comparators.RENDER_DPI,
        "checkpoint_revision": "5b252386ba615bd464a5a26597560eaba87dae5c",
        "scope": "numeric answer, source table page-set recall separately; no per-cell physical box exposed",
    })


def integer_attribute(element, name):
    try:
        return max(1, min(40, int(element.get(name, 1))))
    except (ValueError, TypeError):
        return 1


def logical_rows(markup):
    table = BeautifulSoup(markup, "html.parser").find("table")
    if table is None:
        return []
    carry, expanded = {}, []
    for tr in table.find_all("tr"):
        if tr.find_parent("table") != table:
            continue
        current = {column: cell for column, (_, cell) in carry.items()}
        carry = {column: (count - 1, cell) for column, (count, cell) in carry.items() if count > 1}
        cells = tr.find_all(["td", "th"], recursive=False)
        header = tr.find_parent("thead") is not None or bool(cells and all(cell.name == "th" for cell in cells))
        column = 0
        for cell in cells:
            while column in current:
                column += 1
            text = cell.get_text(" ", strip=True)
            span = integer_attribute(cell, "colspan")
            depth = integer_attribute(cell, "rowspan")
            for offset in range(span):
                if column + offset in current:
                    continue
                current[column + offset] = text
                if depth > 1:
                    carry[column + offset] = depth - 1, text
            column += span
        expanded.append((header, current))
    return expanded


def numeric_candidates(markup, case):
    rows = logical_rows(markup)
    wanted = evidence.key(case["row_label"])
    candidates = []
    for ordinal, (header, body) in enumerate(rows):
        if header or wanted not in [evidence.key(text) for text in body.values()]:
            continue
        title_rows = [cells for is_heading, cells in rows[:ordinal] if is_heading]
        if not title_rows:
            title_rows = [cells for _, cells in rows[:min(3, ordinal)]]
        values = {}
        for role in case["roles"]:
            matches = {}
            for column in body:
                seq = list(dict.fromkeys(row.get(column, "") for row in title_rows))
                seq = [item for item in seq if item]
                forms = seq + [" ".join(seq)] + [" ".join(seq[::-1])]
                similarity = max((binding._label_match(role, item) for item in forms), default=0)
                if similarity and evidence.literal(body[column]):
                    matches[column] = similarity
            if not matches:
                break
            best = max(matches.values())
            tied = [column for column, score in matches.items() if score == best]
            if len(tied) != 1:
                break
            values[role] = (tied[0], best, evidence.literal(body[tied[0]]), body[tied[0]])
        if len(values) == 2 and len({value[0] for value in values.values()}) == 2:
            candidates.append((sum(value[1] for value in values.values()), ordinal, values))
    return candidates


def select(case, folder, result):
    tables = comparators.ovis_tables(folder, case, result)
    wanted = case["table"].split()[-1].casefold()
    rows = []
    for t in tables:
        page_field, table_field = t["id"][1:].split("T")
        source = folder / "pages" / f"page_{int(page_field):04d}.md"
        html = comparators.TABLE_BLOCK.findall(source.read_text(encoding="utf-8").replace("../page_", "page_"))
        if not 1 <= int(table_field) <= len(html):
            continue
        captions = t["captions"]
        matched = [x for x in captions if x["number"] == wanted]
        if captions and not matched:
            continue
        distance = min((x["distance"] for x in matched), default=99)
        for quality, index, values in numeric_candidates(html[int(table_field) - 1], case):
            rank = (not bool(matched), distance, -quality, case["anchor_page"] not in t["pages"])
            rows.append((rank, {"id": t["id"], "pages": t["pages"], "row_index": index,
                                "value": [values[role][2] for role in case["roles"]],
                                "text": [values[role][3] for role in case["roles"]], "captions": captions}))
    rows.sort(key=lambda x: (x[0], x[1]["id"], x[1]["row_index"]))
    if not rows:
        return None
    tied = [prediction for rank, prediction in rows if rank == rows[0][0]]
    if len({tuple(tuple(x) for x in row["value"]) for row in tied}) > 1:
        return None
    return rows[0][1]


def verify_headroom():
    available = int(subprocess.check_output(["nvidia-smi", "-i", "2", "--query-gpu=memory.free",
                                             "--format=csv,noheader,nounits"], text=True).strip())
    if available < 12000:
        raise RuntimeError(f"GPU2 headroom insufficient: {available} MiB")
    return available


def launch():
    server = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", str(comparators.OVIS),
              "--served-model-name", "ovisocr3", "--host", "127.0.0.1", "--port", str(PORT), "--dtype", "bfloat16",
              "--max-model-len", "32768", "--enforce-eager", "--gdn-prefill-backend", "triton",
              "--limit-mm-per-prompt", '{"image":2,"video":0}', "--max-num-seqs", "8",
              "--gpu-memory-utilization", ".20", "--kv-cache-memory-bytes", str(4 * 1024**3)]
    free = verify_headroom()
    binding.write_json(ROOT / "ovis_launch.json", {"pid_parent": os.getpid(), "free_gpu2_mib": free,
                                                   "command": server, "checkpoint_config": binding.digest(comparators.OVIS / "config.json"),
                                                   "checkpoint_index": binding.digest(comparators.OVIS / "revision.json")})
    environment = os.environ | {"CUDA_VISIBLE_DEVICES": "2", "CUDA_HOME": "/usr/local/cuda",
                                "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "OMP_NUM_THREADS": "2",
                                "VLLM_NO_USAGE_STATS": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"}
    with (ROOT / "ovis_server.log").open("x", encoding="utf-8") as log:
        return subprocess.Popen(server, env=environment, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)


def wait_ready(process):
    end = monotonic() + 250
    with httpx.Client(timeout=3, trust_env=False) as client:
        while monotonic() < end:
            if process.poll() is not None:
                raise RuntimeError(f"Own Ovis process exited with {process.returncode}")
            try:
                payload = client.get(f"http://127.0.0.1:{PORT}/v1/models").json()
                if any(row["id"] == "ovisocr3" for row in payload.get("data", ())):
                    return
            except (httpx.HTTPError, ValueError, KeyError):
                pass
            sleep(2)
    raise TimeoutError("Local Ovis service did not load in the window")


def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=5)
    return {"pid": process.pid, "exit_code": process.returncode, "health_port_closed": port_closed()}


def port_closed():
    try:
        with httpx.Client(timeout=2, trust_env=False) as client:
            client.get(f"http://127.0.0.1:{PORT}/v1/models")
    except httpx.HTTPError:
        return True
    return False


def materialize(case):
    here = ART / "source_images" / case["id"]
    here.mkdir(parents=True, exist_ok=True)
    pages = []
    if evidence.sha(case["pdf"]) != case["pdf_sha256"]:
        raise ValueError("Changed original PDF")
    with pymupdf.open(case["pdf"]) as document:
        for page in case["pages"]:
            image = here / f"p{page:04d}.png"
            if not image.exists():
                document[page - 1].get_pixmap(dpi=comparators.RENDER_DPI, colorspace=pymupdf.csRGB, alpha=False).save(image)
            pages.append(str(image))
    return pages


def run_doc(case, vendor):
    here = ART / "official" / case["id"]
    costs = []
    images = materialize(case)
    with httpx.Client(timeout=210, trust_env=False) as client:
        def backend(paths, prompt, folder, stage):
            content = [comparators.image_message(path) for path in paths] + [{"type": "text", "text": prompt}]
            payload = {"model": "ovisocr3", "messages": [{"role": "user", "content": content}],
                       "max_tokens": comparators.OVIS_MAX_TOKENS, "temperature": 0.0,
                       "chat_template_kwargs": {"enable_thinking": False},
                       "mm_processor_kwargs": {"images_kwargs": {"min_pixels": 448 * 448, "max_pixels": 2880 * 2880}}}
            raw, finish, result = comparators.do_request(client, URL, payload, paths, folder / "wire.json")
            costs.append(comparators.cost(result) | {"stage": stage, "http_status": result["http_status"], "finish": finish})
            return raw, finish

        failure = None
        try:
            result = vendor.reconstruct_document(images, here, model_path=comparators.OVIS,
                                                 stage1_prompt="document_structured", backend=backend)
        except RuntimeError as error:
            failure = str(error)
            saved = here / "result.json"
            result = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else {}
    return {"id": case["id"], "status": result.get("status", "failed"), "error": failure or result.get("error"),
            "candidate_pages": case["pages"], "prediction": select(case, here, result) if result and result["parsed_pages"] else None,
            "cost": costs, "official_result": str(here / "result.json")}


def run():
    cases = binding.read_rows(ROOT / "ovis_cohort.jsonl")
    vendor = comparators.vendor_module()
    ART.mkdir(parents=True, exist_ok=True)
    launched = None
    workers = None
    started = perf_counter()
    if not port_closed():
        raise RuntimeError("The requested Ovis port is already in use")
    def interrupted(_, __):
        raise KeyboardInterrupt()
    signal.signal(signal.SIGTERM, interrupted)
    with (ROOT / "ovis_predictions.jsonl").open("x", encoding="utf-8") as output:
        try:
            launched = launch()
            wait_ready(launched)
            workers = ThreadPoolExecutor(max_workers=4)
            for n, result in enumerate(workers.map(lambda case: run_doc(case, vendor), cases), 1):
                output.write(json.dumps(result, ensure_ascii=False) + "\n")
                output.flush()
                print(f"{n}/{len(cases)} {result['id']} {result['status']}", flush=True)
        finally:
            if launched is not None:
                receipt = stop(launched)
                binding.write_json(ROOT / "ovis_service_release.json", receipt | {"seconds": perf_counter() - started})
            if workers is not None:
                workers.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "run"))
    {"prepare": prepare, "run": run}[parser.parse_args().phase]()
