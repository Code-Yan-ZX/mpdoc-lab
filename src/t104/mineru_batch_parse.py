"""Batch-parse rendered pages with MinerU2.5 and cache per-page blocks as JSON.

Resumable: pages whose JSON already exists are skipped. Input pages are produced by
src.t104.render_mineru_pages.

Usage:
  CUDA_VISIBLE_DEVICES=0 /DataDisk1/yzx/doct/artifacts/envs/mineru/bin/python \
      -m src.t104.mineru_batch_parse
"""
import json
import time
from pathlib import Path

from PIL import Image
from mineru_vl_utils import MinerUClient

MODEL = "/DataDisk2/yzx/doct/artifacts/models/MinerU2.5-2509-1.2B"
IN = Path("/DataDisk1/yzx/doct/artifacts/mineru_pages")
OUT = Path("research/results/T104/mineru_pages")


def serialize(blocks):
    out = []
    for b in blocks:
        if isinstance(b, dict):
            out.append(dict(b))
        elif hasattr(b, "__dict__"):
            out.append(dict(b.__dict__))
        else:
            out.append({"value": str(b)})
    return out


def main():
    pages = sorted(IN.glob("*/page_*.png"))
    print(f"pages: {len(pages)}", flush=True)
    todo = []
    for p in pages:
        dst = OUT / p.parent.name / (p.stem + ".json")
        if not dst.exists():
            todo.append((p, dst))
    print(f"todo: {len(todo)} (cached {len(pages) - len(todo)})", flush=True)
    if not todo:
        return
    client = MinerUClient(backend="transformers", model_path=MODEL, use_tqdm=False)
    t0 = time.time()
    for i, (p, dst) in enumerate(todo, 1):
        img = Image.open(p).convert("RGB")
        res = client.two_step_extract(img)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps({"image": str(p), "blocks": serialize(res)}, indent=1, default=str))
        dt = time.time() - t0
        print(f"[{i}/{len(todo)}] {p.parent.name}/{p.stem} blocks={len(res)} "
              f"elapsed={dt/60:.1f}m eta={dt/i*(len(todo)-i)/60:.1f}m", flush=True)
    print(f"done {len(todo)} pages in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()