"""Smoke test for the independent MinerU2.5 environment on one table page.

The env is built on /DataDisk1 (see research/ENV.md, 2026-12-19) because
/DataDisk2 has insufficient free space. This script only checks that the
transformers backend loads the local MinerU2.5-2509-1.2B weights and returns
layout/table blocks for a page where POTATR grids were incomplete.

Usage:
  CUDA_VISIBLE_DEVICES=0 /DataDisk1/yzx/doct/artifacts/envs/mineru/bin/python \
      -m src.t104.mineru_smoke [page.png]
"""
import json
import sys
from pathlib import Path

from PIL import Image
from mineru_vl_utils import MinerUClient

MODEL = "/DataDisk2/yzx/doct/artifacts/models/MinerU2.5-2509-1.2B"
DEFAULT_IMG = "/DataDisk2/yzx/doct/artifacts/pagecache/dpi150/PMC10572221/page_0006.png"
OUT = Path("research/results/T104/mineru_smoke.json")


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IMG
    img = Image.open(path).convert("RGB")
    print(f"image {path} size={img.size}", flush=True)
    client = MinerUClient(backend="transformers", model_path=MODEL, use_tqdm=False)
    res = client.two_step_extract(img)
    print(f"result type={type(res)}", flush=True)
    print(f"attrs={[a for a in dir(res) if not a.startswith('_')][:30]}", flush=True)
    blocks = getattr(res, "blocks", None) or getattr(res, "layout_result", None) or res
    if isinstance(blocks, list):
        print(f"n_blocks={len(blocks)}", flush=True)
        for b in blocks[:80]:
            bt = getattr(b, "type", None)
            content = getattr(b, "content", "") or getattr(b, "text", "")
            print(f"BLOCK {bt} {str(content)[:200].replace(chr(10), ' ')}", flush=True)
    else:
        print(str(res)[:4000], flush=True)
    def _serial(b):
        if isinstance(b, dict):
            return dict(b)
        if hasattr(b, "__dict__"):
            return dict(b.__dict__)
        return str(b)

    serial = [_serial(b) for b in blocks] if isinstance(blocks, list) else blocks
    OUT.write_text(json.dumps({"image": path, "blocks": serial}, indent=1, default=str))
    print(f"wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()