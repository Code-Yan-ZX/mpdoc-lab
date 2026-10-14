# T013 runner — within-page region ablation on single-evidence-page questions.
#
# Population: answerable questions with exactly 1 GT evidence page (n=478), all with
# MinerU parses (T009) at $ARTIFACT_ROOT/DocLens/data/MMLongBenchDoc/documents/<stem>/MinerU_Page{n}/.
#
# Arms (same legacy reader prompt/sampling as T011/T012 — image-only, T=0.1):
#   P0: full evidence page, unmodified
#   P1: text blocks scored irrelevant -> grey-masked; visual blocks (image/table) kept;
#       keeps >=1 block (the whole page if nothing scored relevant)
#   P2: crop to union bbox of relevant blocks + visual blocks, upscale x2
#
# Block relevance: ONE text-only Qwen call per question scoring MinerU text blocks
# (ids + content, truncated). Visual blocks always kept (masking charts could destroy
# figure evidence; text noise is the dominant interference — documented interpretation).
#
# MinerU coords are dpi-200 pixels (page_size); our renders are dpi-150 -> scale 0.75.
import os, sys, json, argparse, asyncio, traceback, re

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src", "t011"))

import fitz
from openai import AsyncOpenAI
from run_t011 import render_pages, _SyncClientWrap  # reuse verified infra (async-safe via loop)

MINERU = os.environ.get(
    "T013_MINERU",
    "/home/yzx/doct/artifacts/DocLens/data/MMLongBenchDoc/documents")
SCALE = 150.0 / 200.0
VISUAL_TYPES = {"image", "table"}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=["P0", "P1", "P2"])
    p.add_argument("--input_file", default=f"{REPO}/data/MMLongBench/samples.json")
    p.add_argument("--documents_dir", default=f"{REPO}/data/MMLongBench/documents")
    p.add_argument("--output_dir", default=f"{REPO}/research/results/T013")
    p.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--api_key", default="EMPTY")
    p.add_argument("--model", default="docmemo-model")
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--n_jobs", type=int, default=24)
    p.add_argument("--temperature", type=float, default=0.1)
    return p.parse_args()


def load_blocks(doc_id, page_1idx):
    """-> (list of {idx,type,bbox,text}, page_size) from MinerU middle.json."""
    stem = doc_id[:-4] if doc_id.endswith(".pdf") else doc_id
    fp = os.path.join(MINERU, stem, f"MinerU_Page{page_1idx}", f"{page_1idx}_middle.json")
    with open(fp) as f:
        d = json.load(f)
    pg = d["pdf_info"][0]
    size = pg["page_size"]
    blocks = []
    i = 0
    for b in pg["para_blocks"]:
        texts = []
        for ln in b.get("lines", []):
            for sp in ln.get("spans", []):
                if sp.get("content"):
                    texts.append(sp["content"])
        blocks.append({"idx": i, "type": b.get("type", "text"),
                       "bbox": b["bbox"], "text": " ".join(texts)[:600]})
        i += 1
    return blocks, size


RELEVANCE_PROMPT = """You are given blocks of text extracted from one PDF page (in reading order) and a question about that page.

Question: {question}

Blocks:
{blocks}

Task: decide which block ids contain information needed to answer the question (direct evidence). Be inclusive: include a block if it contains the value, label, axis, caption or numbers needed. Do NOT include blocks that merely share the topic.

Output STRICT JSON: {{"relevant_ids": [..block ids..]}}
JSON:"""


async def score_blocks(client, args, question, blocks, loop):
    tblocks = [b for b in blocks if b["type"] not in VISUAL_TYPES and b["text"].strip()]
    if not tblocks:
        return set()
    listing = "\n".join(f"[{b['idx']}] ({b['type']}) {b['text'][:300]}" for b in tblocks)
    prompt = RELEVANCE_PROMPT.replace("{question}", question).replace("{blocks}", listing)
    sync = _SyncClientWrap(client, args.model, loop)
    resp = await asyncio.to_thread(
        sync.create, model=args.model, messages=[{"role": "user", "content": prompt}],
        max_tokens=512, temperature=0.0, top_p=0.95,
    )
    txt = resp.choices[0].message.content or ""
    m = re.search(r"\{[^{}]*\}", txt, re.S)
    ids = set()
    if m:
        try:
            ids = {int(x) for x in json.loads(m.group(0)).get("relevant_ids", []) if str(x).strip().lstrip("-").isdigit()}
        except Exception:
            pass
    return ids


def build_p1(img_src_size, blocks, relevant, page_img):
    """Grey-mask irrelevant TEXT blocks (visual blocks kept). Returns PIL-free numpy-free PNG bytes path via fitz."""
    # work directly on a pixmap copy using PyMuPDF: draw grey rects onto a new pixmap
    # simplest: use PIL
    from PIL import Image, ImageDraw
    im = Image.open(page_img).convert("RGB")
    W, H = im.size
    sx = W / (img_src_size[0] * 1.0)  # MinerU page_size is in dpi-200 px; img is dpi-150
    sy = H / (img_src_size[1] * 1.0)
    dr = ImageDraw.Draw(im)
    n_masked = 0
    for b in blocks:
        if b["type"] in VISUAL_TYPES:
            continue
        if b["idx"] in relevant:
            continue
        x0, y0, x1, y1 = b["bbox"]  # MinerU dpi-200 px; scaled to render size below
        x0, x1 = x0 * sx, x1 * sx
        y0, y1 = y0 * sy, y1 * sy
        dr.rectangle([x0, y0, x1, y1], fill=(128, 128, 128))
        n_masked += 1
    return im, n_masked


def build_p2(img_src_size, blocks, relevant, page_img):
    from PIL import Image
    im = Image.open(page_img).convert("RGB")
    W, H = im.size
    sx = W / img_src_size[0]
    sy = H / img_src_size[1]
    keep = [b for b in blocks if b["type"] in VISUAL_TYPES or b["idx"] in relevant]
    if not keep:
        keep = blocks
    x0 = max(0, min(b["bbox"][0] for b in keep) * sx - 10)
    y0 = max(0, min(b["bbox"][1] for b in keep) * sy - 10)
    x1 = min(W, max(b["bbox"][2] for b in keep) * sx + 10)
    y1 = min(H, max(b["bbox"][3] for b in keep) * sy + 10)
    crop = im.crop((int(x0), int(y0), int(x1), int(y1)))
    # upscale so the crop's larger dimension ~= original page larger dimension (min x2)
    f = max(2.0, max(W, H) / max(crop.size))
    crop = crop.resize((int(crop.width * f), int(crop.height * f)), Image.LANCZOS)
    return crop, [round(v, 1) for v in (x0, y0, x1, y1)], round(f, 2)


async def run_one(sem, args, client, loop, sample, out_f, lock):
    page = sample["evidence_pages"][0]
    row = {"doc_id": sample["doc_id"], "question": sample["question"], "arm": args.arm,
           "page": page}
    try:
        async with sem:
            pdf = os.path.join(args.documents_dir, sample["doc_id"])
            png_b64 = (await asyncio.to_thread(render_pages, pdf, [page], 150))[0]
            if args.arm == "P0":
                final_img_b64 = png_b64
                row.update(n_blocks=None)
            else:
                blocks, size = await asyncio.to_thread(load_blocks, sample["doc_id"], page)
                relevant = await score_blocks(client, args, sample["question"], blocks, loop)
                import base64, tempfile
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                    tf.write(base64.b64decode(png_b64))
                    tmp_png = tf.name
                if args.arm == "P1":
                    if relevant:
                        im, n_masked = await asyncio.to_thread(
                            build_p1, size, blocks, relevant, tmp_png)
                    else:  # nothing scored relevant -> keep whole page (no mask)
                        from PIL import Image
                        im = Image.open(tmp_png).convert("RGB")
                        n_masked = 0
                    import io, base64 as b64mod
                    buf = io.BytesIO()
                    im.save(buf, "PNG")
                    final_img_b64 = b64mod.b64encode(buf.getvalue()).decode()
                    row.update(n_blocks=len(blocks), n_relevant=len(relevant), n_masked=n_masked)
                else:
                    if relevant:
                        im, bbox, upf = await asyncio.to_thread(
                            build_p2, size, blocks, relevant, tmp_png)
                    else:
                        from PIL import Image
                        im = Image.open(tmp_png).convert("RGB")
                        bbox, upf = None, 1.0
                    import io, base64 as b64mod
                    buf = io.BytesIO()
                    im.save(buf, "PNG")
                    final_img_b64 = b64mod.b64encode(buf.getvalue()).decode()
                    row.update(n_blocks=len(blocks), n_relevant=len(relevant),
                               crop_bbox=bbox, upscale=upf)
                os.unlink(tmp_png)

            prompt = f"""You are an AI assistant analyzing document pages to answer a question. You are given page image(s).

Question: {sample['question']}

Answer based only on the attached page image(s). If the image does not contain the answer, say the document does not contain the information.

YOUR ANSWER:"""
            sync = _SyncClientWrap(client, args.model, loop)
            resp = await asyncio.to_thread(
                sync.create, model=args.model,
                messages=[{"role": "user", "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url",
                     "image_url": {"url": f"data:image/png;base64,{final_img_b64}",
                                   "detail": "high"}}]}],
                max_tokens=args.max_tokens, temperature=args.temperature, top_p=0.95,
            )
            ans = (resp.choices[0].message.content or "").strip()
            if re.search(r"does not contain the information|no answers found", ans, re.I):
                ans = "Not answerable"
            row.update(final_answer=ans, raw=ans[:3000])
    except Exception:
        row["error"] = traceback.format_exc()[-1500:]
        row.setdefault("final_answer", "")
    async with lock:
        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        out_f.flush()


async def main_async():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    samples = [s for s in json.load(open(args.input_file))
               if s["answer"] != "Not answerable"
               and isinstance(s["evidence_pages"], list) and len(s["evidence_pages"]) == 1
               and os.path.exists(os.path.join(
                   MINERU, s["doc_id"][:-4],
                   f"MinerU_Page{s['evidence_pages'][0]}",
                   f"{s['evidence_pages'][0]}_middle.json"))]
    if args.limit:
        samples = samples[: args.limit]
    done = set()
    spath = os.path.join(args.output_dir, f"{args.arm}_samples.jsonl")
    if os.path.exists(spath):
        for line in open(spath):
            try:
                r = json.loads(line)
                if "error" not in r:
                    done.add(f"{r['doc_id']}|{r['question']}")
            except Exception:
                pass
    todo = [s for s in samples if f"{s['doc_id']}|{s['question']}" not in done]
    print(f"[T013:{args.arm}] population={len(samples)} done={len(done)} todo={len(todo)}",
          flush=True)
    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=600, max_retries=2)
    loop = asyncio.get_running_loop()
    sem = asyncio.Semaphore(args.n_jobs)
    lock = asyncio.Lock()
    with open(spath, "a") as out_f:
        await asyncio.gather(*[run_one(sem, args, client, loop, s, out_f, lock)
                               for s in todo])
    print(f"[T013:{args.arm}] COMPLETE", flush=True)


if __name__ == "__main__":
    asyncio.run(main_async())
