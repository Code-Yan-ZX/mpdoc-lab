# T011 runner — oracle evidence pages vs +random vs +confusable distractors.
#
# Arm page selection (budget 9, 1-indexed pages, distractors never overlap evidence):
#   E  : evidence_pages[:9]                       (NA questions -> 0 pages)
#   ER : E + random non-evidence pages to fill 9  (NA -> 9 random pages, seed 42)
#   EC : E + highest-ranked non-evidence pages from top_pages_k30_full.json (NA -> top-9)
#
# Reader = legacy SimpleDoc+ QA call, verbatim prompt `prompts/doc_qa_prompt.txt`,
# document_summary empty, PAGE_TEXT empty (R2 ran with empty page text — T007 report),
# images dpi=150, greedy T=0, single call (no query_update loop). Output schema matches
# the judge input format used by T002 (`{"input":..., "final_answer":...}`).
#
# Resumable: appends one line per sample to <out>_samples.jsonl, skips done keys.
import os, sys, json, argparse, asyncio, random, base64, hashlib, traceback

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

import fitz
from openai import AsyncOpenAI
from modules.step03_target_page_qa import query_llm_with_images, postprocess_answer

BUDGET = 9


class _Args:
    text_only = False


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=["E", "ER", "EC"])
    p.add_argument("--input_file", default=f"{REPO}/data/MMLongBench/samples.json")
    p.add_argument("--documents_dir", default=f"{REPO}/data/MMLongBench/documents")
    p.add_argument("--top_pages_file",
                   default=f"{REPO}/data/MMLongBench/query_top_pages/top_pages_k30_full.json")
    p.add_argument("--prompt_file", default=f"{REPO}/prompts/doc_qa_prompt.txt")
    p.add_argument("--output_dir", default=f"{REPO}/research/results/T011")
    p.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--api_key", default="EMPTY")
    p.add_argument("--model", default="docmemo-model")
    p.add_argument("--image_dpi", type=int, default=150)
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--limit", type=int, default=None, help="smoke: first N samples")
    p.add_argument("--n_jobs", type=int, default=48)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def load_top_pages(path):
    with open(path) as f:
        data = json.load(f)
    idx = {}
    for v in data["entries"].values():
        idx[(v["doc_id"], " ".join(v["question"].split()))] = v["top_pages"]
    return idx


PAGECACHE = os.environ.get(
    "T011_PAGECACHE",
    os.path.join(os.environ.get("ARTIFACT_ROOT", "/home/yzx/doct/artifacts"), "pagecache/dpi150"),
)


def render_pages(pdf_path, pages_1idx, dpi):
    """Render pages (1-indexed, ascending) to base64 PNGs, matching the legacy converter.
    Disk-cached per (doc, page) — arms and later tasks reuse the same renders."""
    stem = os.path.basename(pdf_path)[: -len(".pdf")]
    ddir = os.path.join(PAGECACHE, stem)
    os.makedirs(ddir, exist_ok=True)
    imgs = []
    missing = []
    for pn in sorted(set(pages_1idx)):
        fp = os.path.join(ddir, f"page_{pn:04d}.png")
        if os.path.exists(fp):
            with open(fp, "rb") as f:
                imgs.append(base64.b64encode(f.read()).decode())
        else:
            missing.append((pn, fp))
    if missing:
        doc = fitz.open(pdf_path)
        for pn, fp in missing:
            if 1 <= pn <= doc.page_count:
                data = doc.load_page(pn - 1).get_pixmap(dpi=dpi).tobytes("png")
                with open(fp, "wb") as f:
                    f.write(data)
                imgs.append(base64.b64encode(data).decode())
        doc.close()
    return imgs


def pick_pages(sample, arm, top_pages_idx, doc_pagecount, seed):
    ev = [p for p in sample["evidence_pages"] if isinstance(p, int)]
    is_na = sample["answer"] == "Not answerable"
    if arm == "E":
        return ev[:BUDGET], {"n_ev": len(ev)}
    n_pages = doc_pagecount[sample["doc_id"]]
    evidence = set(ev)
    if arm == "ER":
        rng = random.Random(f"{seed}|{sample['doc_id']}|{sample['question']}")
        pool = [p for p in range(1, n_pages + 1) if p not in evidence]
        rng.shuffle(pool)
        n_ev = min(len(ev), BUDGET)
        fill = pool[: BUDGET - n_ev] if not is_na else pool[:BUDGET]
        meta = {"n_ev": len(ev), "fill": sorted(fill), "pool_size": len(pool)}
        return sorted(ev[:n_ev] + fill), meta
    if arm == "EC":
        ranked = top_pages_idx.get((sample["doc_id"], " ".join(sample["question"].split())), [])
        fill = [p for p in ranked if p not in evidence]
        if is_na:
            pages = sorted(fill[:BUDGET])
        else:
            n_ev = min(len(ev), BUDGET)
            pages = sorted(ev[:n_ev] + fill[: BUDGET - n_ev])
        meta = {"n_ev": len(ev), "fill": [p for p in pages if p not in evidence],
                "rank_pool": len(ranked)}
        return pages, meta
    raise ValueError(arm)


async def run_one(sem, client, args, sample, top_pages_idx, doc_pagecount, out_f, lock,
                  sync_client):
    key = f"{sample['doc_id']}|{sample['question']}"
    async with sem:
        try:
            pdf = os.path.join(args.documents_dir, sample["doc_id"])
            pages, meta = pick_pages(sample, args.arm, top_pages_idx, doc_pagecount, args.seed)
            # NOTE: must run off-loop — fitz rendering blocks; running it inline stalls the event loop
            imgs = await asyncio.to_thread(render_pages, pdf, pages, args.image_dpi) if pages else []
            # legacy reader call: empty summary, empty page text (R2 parity)
            response = await asyncio.to_thread(
                query_llm_with_images,
                sample["question"], imgs, args.model, sync_client,
                args.max_tokens, args.prompt_file, pages, None, "", _Args,
            )
            pred, ptype = postprocess_answer(response or "")
            final = pred if ptype in ("answer", "not_answerable", "fallback") else (pred or "")
            if ptype == "not_answerable":
                final = "Not answerable"
            row = {"doc_id": sample["doc_id"], "question": sample["question"],
                   "arm": args.arm, "pages": pages, "meta": meta,
                   "response_type": ptype, "predicted_answer": final,
                   "raw_response": (response or "")[:4000]}
        except Exception:
            row = {"doc_id": sample["doc_id"], "question": sample["question"],
                   "arm": args.arm, "error": traceback.format_exc()[-1500:],
                   "predicted_answer": "", "pages": [], "meta": {}}
        async with lock:
            out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            out_f.flush()


class _SyncClientWrap:
    """query_llm_with_images expects a sync client exposing .create(...). Bridge to the
    shared AsyncOpenAI via the main event loop so all calls share one connection pool."""
    def __init__(self, client, model, loop):
        self.client = client
        self.model = model
        self.loop = loop

    def create(self, **kw):
        kw.pop("model", None)
        fut = asyncio.run_coroutine_threadsafe(self._acreate(kw), self.loop)
        return fut.result(timeout=600)

    async def _acreate(self, kw):
        return await self.client.chat.completions.create(model=self.model, **kw)


async def main_async():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    samples = json.load(open(args.input_file))
    if args.limit:
        samples = samples[: args.limit]
    top_idx = load_top_pages(args.top_pages_file)

    doc_pagecount = {}
    for s in samples:
        if s["doc_id"] not in doc_pagecount:
            with fitz.open(os.path.join(args.documents_dir, s["doc_id"])) as d:
                doc_pagecount[s["doc_id"]] = d.page_count

    done = set()
    samples_path = os.path.join(args.output_dir, f"{args.arm}_samples.jsonl")
    if os.path.exists(samples_path):
        with open(samples_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    if "error" not in r:
                        done.add(f"{r['doc_id']}|{r['question']}")
                except Exception:
                    pass
    todo = [s for s in samples if f"{s['doc_id']}|{s['question']}" not in done]
    print(f"[T011:{args.arm}] total={len(samples)} done={len(done)} todo={len(todo)}", flush=True)

    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=600, max_retries=2)
    loop = asyncio.get_running_loop()
    sync_client = _SyncClientWrap(client, args.model, loop)
    sem = asyncio.Semaphore(args.n_jobs)
    lock = asyncio.Lock()
    with open(samples_path, "a") as out_f:
        await asyncio.gather(*[
            run_one(sem, client, args, s, top_idx, doc_pagecount, out_f, lock, sync_client)
            for s in todo
        ])
    print(f"[T011:{args.arm}] COMPLETE", flush=True)


if __name__ == "__main__":
    asyncio.run(main_async())
