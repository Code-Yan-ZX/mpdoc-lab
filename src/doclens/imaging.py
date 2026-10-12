"""T009 - DocLens reproduction: image + token-budget helpers.

Page PNGs are the pre-rendered dpi=144 renders used by T002/T008
(`$ARTIFACT_ROOT/molorag/tmp_imgs/MMLong/{doc_id_stem}-{page}.png`, 1-indexed),
so every image fed to the models is identical to our SimpleDoc+ runs.

Token estimate uses the Qwen-VL rule for this model (patch 16, merge 2):
  image_tokens ~= pixels / (16*16) / (2*2) = pixels / 1024
Text estimate: ~3.5 chars/token for English document text (conservative 3.0).
"""
import base64
import io
import os
from PIL import Image

ART = "/home/yzx/doct/artifacts"
IMG_DIR = f"{ART}/molorag/tmp_imgs/MMLong"
PARSE_DIR = f"{ART}/doclens/parse"
DOC_DIR = "/home/yzx/doct/mpdoc-lab/data/MMLongBench/documents"
OUT_DIR = "/home/yzx/doct/mpdoc-lab/research/results/T009"

# token budgets (safety margins below --max-model-len 131072)
NAV_BUDGET = 100_000          # per Page-Navigator request (chunk threshold)
ANSWER_BUDGET = 110_000       # per Answer-Sampler request (before halving)

NAV_PAGE_PIXEL_BUDGET = 700_000   # ~684 tok/page -> 48-page doc ~33K img tokens


def doc_stem(doc_id: str) -> str:
    return doc_id[:-4] if doc_id.endswith(".pdf") else doc_id


def page_png(doc_id: str, page: int) -> str:
    return f"{IMG_DIR}/{doc_stem(doc_id)}-{page}.png"


def encode_image(img: Image.Image, max_pixels: int) -> str:
    """PIL image -> base64 PNG, downscaled (aspect kept, dims rounded to /16)
    so that w*h <= max_pixels. Mirrors the paper's 'reduce resolution' fallback."""
    if max_pixels and img.width * img.height > max_pixels:
        scale = (max_pixels / (img.width * img.height)) ** 0.5
        w = max(16, int(img.width * scale) // 16 * 16)
        h = max(16, int(img.height * scale) // 16 * 16)
        img = img.resize((w, h), Image.LANCZOS)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def image_part(path: str, max_pixels: int, cache: dict | None = None) -> dict:
    key = (path, max_pixels)
    if cache is not None and key in cache:
        return cache[key]
    img = Image.open(path).convert("RGB")
    part = {"type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{encode_image(img, max_pixels)}"}}
    if cache is not None:
        cache[key] = part
    return part


def crop_part(page_path: str, bbox_norm: list, max_pixels: int) -> dict | None:
    """Crop a visual element (figure/table) from a page screenshot by normalised
    bbox [x0,y0,x1,y1] in [0,1] page coordinates (Eq. 8 of the paper:
    V_k = {Crop(P_k, bbox)})."""
    try:
        img = Image.open(page_path).convert("RGB")
        w, h = img.size
        x0, y0, x1, y1 = bbox_norm
        box = (max(0, int(x0 * w)), max(0, int(y0 * h)),
               min(w, int(x1 * w)), min(h, int(y1 * h)))
        if box[2] - box[0] < 8 or box[3] - box[1] < 8:
            return None
        return {"type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{encode_image(img.crop(box), max_pixels)}"}}
    except Exception:
        return None


def est_text_tokens(s: str) -> int:
    return int(len(s or "") / 3.0)


def est_image_tokens(max_pixels: int) -> int:
    return max_pixels // 1024
