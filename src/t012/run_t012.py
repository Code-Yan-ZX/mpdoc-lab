# T012 runner — SLEUTH same-config reproduction (arXiv 2511.22850) + candidate controls.
#
# Arms:
#   B  : ColQwen top-5 pages -> direct QA (paper "Base inference" baseline)
#   S0 : full SLEUTH (Clue Discovery || Page Screening -> Difficulty -> Core Decision)
#        on ColQwen top-5 candidates
#   S1 : full SLEUTH on the exact pages SimpleDoc+ A0 fed to QA (full_R2_results.json)
#
# Backbone Qwen3.5-9B (docmemo-model @ vLLM), T=0.1 everywhere (paper §4.1),
# prompts verbatim from Appendix F in src/t012/prompts/, judge = gpt-6-luna (separate).
# Retention rule (paper-implicit, see task spec): drop page only if screening says
# Irrelevant; pure-text pages kept iff clue discovery found relevant evidence.
import os, sys, json, argparse, asyncio, base64, traceback, re

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

import fitz
from openai import AsyncOpenAI
from modules.step03_target_page_qa import postprocess_answer  # not used for final, kept for parity if needed
sys.path.insert(0, os.path.join(REPO, "src", "t011"))
from run_t011 import render_pages, load_top_pages, _SyncClientWrap  # reuse verified infra

PDIR = os.path.join(REPO, "src", "t012", "prompts")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--arm", required=True, choices=["B", "S0", "S1"])
    p.add_argument("--input_file", default=f"{REPO}/data/MMLongBench/samples.json")
    p.add_argument("--documents_dir", default=f"{REPO}/data/MMLongBench/documents")
    p.add_argument("--top_pages_file",
                   default=f"{REPO}/data/MMLongBench/query_top_pages/top_pages_k30_full.json")
    p.add_argument("--r2_results_file",
                   default=f"{REPO}/research/results/T002/full_R2_results.json")
    p.add_argument("--output_dir", default=f"{REPO}/research/results/T012")
    p.add_argument("--base_url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--api_key", default="EMPTY")
    p.add_argument("--model", default="docmemo-model")
    p.add_argument("--image_dpi", type=int, default=150)
    p.add_argument("--max_tokens", type=int, default=2048)
    p.add_argument("--topk", type=int, default=5, help="S0/B candidate count")
    p.add_argument("--s1_cap", type=int, default=9)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--n_jobs", type=int, default=12, help="questions in flight")
    p.add_argument("--out_tag", default="", help="filename suffix, e.g. _shard0")
    p.add_argument("--temperature", type=float, default=0.1)
    return p.parse_args()


def load_r2_pages(path):
    """doc_id+question -> the pages SimpleDoc+ A0 actually used (already capped 9 by system)."""
    data = json.load(open(path))
    idx = {}
    for r in data:
        idx[(r["input"]["doc_id"], " ".join(r["input"]["question"].split()))] = \
            [int(p) for p in r.get("relevant_pages", []) if str(p).lstrip("-").isdigit()]
    return idx


async def chat(client, model, content, max_tokens, temperature):
    resp = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": content}],
        max_tokens=max_tokens, temperature=temperature, top_p=0.95,
    )
    return resp.choices[0].message.content or ""


def text_part(s):
    return {"type": "text", "text": s}


def img_part(b64):
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}}


def parse_json_loose(s):
    m = re.search(r"\{.*\}", s, re.S)
    if m:
        try:
            return json.loads(m.group(0)), True
        except Exception:
            pass
    return {"_raw": s}, False


async def run_one(sem, args, client, loop, sample, cand_pages, out_f, lock):
    key = f"{args.arm}|{sample['doc_id']}|{sample['question']}"
    row = {"doc_id": sample["doc_id"], "question": sample["question"], "arm": args.arm,
           "candidates": cand_pages}
    try:
        async with sem:
            pdf = os.path.join(args.documents_dir, sample["doc_id"])
            imgs = await asyncio.to_thread(render_pages, pdf, cand_pages, args.image_dpi) \
                if cand_pages else []
            q = sample["question"]

            if args.arm == "B":
                prompt = (
                    "You are an expert at answering questions about document pages. "
                    "Answer based only on the attached page images. If the pages do not "
                    "contain the answer, say 'No answers found!'.\n\n"
                    f"QUERY: {q}\n\nYOUR ANSWER:"
                )
                content = [text_part(prompt)] + [img_part(b) for b in imgs]
                raw = await chat(client, args.model, content, args.max_tokens, args.temperature)
                row.update(final_answer=raw.strip(), response_type="base")
            else:
                # Stage 1 (parallel per page): Clue Discovery + Page Screening
                clue_p = open(f"{PDIR}/clue_discovery.txt").read()
                screen_p = open(f"{PDIR}/page_screening.txt").read()

                async def one_page(i, pn, b64):
                    ctext = clue_p.replace("{question}", q).replace("{page_num}", str(pn))
                    stext = screen_p.replace("{question}", q).replace("{page_number}", str(pn))
                    clue_raw = await chat(client, args.model,
                                          [text_part(ctext), img_part(b64)], args.max_tokens,
                                          args.temperature)
                    scr_raw = await chat(client, args.model,
                                         [text_part(stext), img_part(b64)], args.max_tokens,
                                         args.temperature)
                    return pn, clue_raw, scr_raw

                results = await asyncio.gather(*[
                    one_page(i, pn, b64) for i, (pn, b64) in enumerate(zip(cand_pages, imgs))
                ])
                clues, screenings, retained = [], [], []
                for pn, clue_raw, scr_raw in results:
                    cj, cok = parse_json_loose(clue_raw)
                    sj, sok = parse_json_loose(scr_raw)
                    rel = str(sj.get("Relevance", sj.get("relevance", "")))
                    has_chart = str(sj.get("Has_Chart", sj.get("has_chart", "")))
                    keep = ("Irrelevant" not in rel) or (
                        "Irrelevant" in rel and cj.get("has_relevant_evidence") is True)
                    # pure-text ("none") pages: keep iff clue agent found relevant evidence
                    if rel.lower() == "none" or (not rel and has_chart.lower() == "no"):
                        keep = cj.get("has_relevant_evidence") is True
                    clues.append({"page": pn, "clue": cj, "clue_parse_ok": cok})
                    screenings.append({"page": pn, "screen": sj, "screen_parse_ok": sok,
                                       "relevance": rel, "has_chart": has_chart, "kept": keep})
                    if keep:
                        retained.append(pn)
                row.update(clues=clues, screenings=screenings)

                # keep candidate order for retained pages (render_pages may drop
                # out-of-range pages, so index by page number, not position)
                pn2img = dict(zip(sorted(set(cand_pages)), imgs))
                ret_pages = [pn for pn in cand_pages if pn in retained and pn in pn2img]
                ret_imgs = [pn2img[pn] for pn in ret_pages]

                ev_summary = "\n\n".join(
                    f"--- Page {c['page']} evidence ---\n"
                    + (json.dumps(c["clue"], ensure_ascii=False)
                       if c["clue_parse_ok"] else str(c["clue"].get("_raw", ""))[:2000])
                    for c in clues if c["page"] in ret_pages
                ) or "(no evidence recorded)"

                # Stage 2: Difficulty Assessment (text-only)
                diff_p = open(f"{PDIR}/difficulty.txt").read()
                diff_in = diff_p.replace("{question}", q).replace(
                    "Structured Context ( 𝒞 )", "").replace("{context}", ev_summary[:12000])
                # the verbatim template has no {context} placeholder; append context explicitly
                diff_in += f"\n\nStructured Context C:\n{ev_summary[:12000]}"
                diff_raw = await chat(client, args.model, diff_in, 1024, args.temperature)
                dj, dok = parse_json_loose(diff_raw)
                instr = str(dj.get("instruction_set", ""))[:2000]
                dlevel = dj.get("difficulty_level")
                row.update(difficulty=dj, difficulty_parse_ok=dok)

                # Stage 3: Core Decision (with visuals if any pages retained)
                dv = open(f"{PDIR}/decision_visual.txt").read()
                dt = open(f"{PDIR}/decision_text.txt").read()
                tmpl = dv if ret_pages else dt
                vis_sec = ("\nPAGE IMAGES: attached at the end of this message."
                           if ret_pages else "")
                prompt = (tmpl.replace("{question}", q)
                          .replace("{instruction_set}", instr or "(none)")
                          .replace("{num_pages}", str(len(ret_pages)))
                          .replace("{evidence_summary}", ev_summary[:24000])
                          .replace("{visual_evidence_section}", vis_sec))
                content = [text_part(prompt)] + [img_part(b) for b in ret_imgs]
                raw = await chat(client, args.model, content, args.max_tokens, args.temperature)
                ans = raw.strip()
                rtype = "answer"
                if re.search(r"no answers found", ans, re.I):
                    ans, rtype = "Not answerable", "not_answerable"
                row.update(final_answer=ans, response_type=rtype,
                           retained_pages=ret_pages, raw_decision=ans[:4000])
    except Exception:
        row["error"] = traceback.format_exc()[-1500:]
        row.setdefault("final_answer", "")
    async with lock:
        out_f.write(json.dumps(row, ensure_ascii=False) + "\n")
        out_f.flush()


async def main_async():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    samples = json.load(open(args.input_file))
    if args.limit:
        samples = samples[: args.limit]
    r2idx = load_r2_pages(args.r2_results_file) if args.arm == "S1" else None
    top_idx = load_top_pages(args.top_pages_file)

    cands = []
    for s in samples:
        k = (s["doc_id"], " ".join(s["question"].split()))
        if args.arm in ("B", "S0"):
            ranked = top_idx.get(k, [])[: args.topk]
        else:
            ranked = r2idx.get(k, [])[: args.s1_cap]
        cands.append(ranked)

    done = set()
    spath = os.path.join(args.output_dir, f"{args.arm}{args.out_tag}_samples.jsonl")
    if os.path.exists(spath):
        for line in open(spath):
            try:
                r = json.loads(line)
                if "error" not in r:
                    done.add(f"{r['doc_id']}|{r['question']}")
            except Exception:
                pass
    todo = [(s, c) for s, c in zip(samples, cands)
            if f"{s['doc_id']}|{s['question']}" not in done]
    print(f"[T012:{args.arm}] total={len(samples)} done={len(done)} todo={len(todo)}", flush=True)

    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key, timeout=600, max_retries=2)
    loop = asyncio.get_running_loop()
    sem = asyncio.Semaphore(args.n_jobs)
    lock = asyncio.Lock()
    with open(spath, "a") as out_f:
        await asyncio.gather(*[
            run_one(sem, args, client, loop, s, c, out_f, lock) for s, c in todo
        ])
    print(f"[T012:{args.arm}] COMPLETE", flush=True)


if __name__ == "__main__":
    asyncio.run(main_async())
