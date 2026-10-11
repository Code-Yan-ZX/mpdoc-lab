"""T008 - MoLoRAG reproduction, Step 1: page indexing.

Adapted verbatim from MoLoRAG VLMRetriever/index.py (WxxShirley/MoLoRAG, EMNLP 2025).
Deviations (speed only, no logic change):
  - local model/dir paths; our 135 MMLongBench PDFs (data/MMLongBench/documents)
  - page PNG rendering parallelized across docs with multiprocessing (same dpi=144)
  - resumable: skip docs whose embeddings .pt already exist
"""
import os
import argparse
import torch
from pdf2image import convert_from_path
from multiprocessing import Pool
from tqdm import tqdm
from colpali_engine.models import ColPali, ColPaliProcessor

REPO = "/home/yzx/doct/mpdoc-lab"
DOC_DIR = f"{REPO}/data/MMLongBench/documents"
ART = "/home/yzx/doct/artifacts/molorag"
from retrieve_core import patch_colpali_adapter, COLPALI_PATH


def render_doc(task):
    doc_path, doc_id, img_save_dir, dpi = task
    # their code renders ALL pages of every doc at dpi=144 (index.py save_img + datautil)
    page_images = convert_from_path(doc_path, dpi=dpi)
    for page_num, page_snapshot in enumerate(page_images):
        # re-index the page number to start from 1 (verbatim comment/logic)
        out = f"{img_save_dir}/{doc_id}-{page_num + 1}.png"
        if not os.path.exists(out):
            page_snapshot.save(out, "PNG")
    return doc_id, len(page_images)


def encode_document(model, processor, device, doc_path, doc_id, save_dir,
                    batch_size=32, resolution=144, img_save_dir=None):
    # load the pre-rendered dpi=144 PNGs (identical pixels to convert_from_path(dpi=144),
    # avoids re-converting every PDF a second time)
    if img_save_dir and os.path.isdir(img_save_dir):
        from PIL import Image
        pngs = sorted((f for f in os.listdir(img_save_dir)
                       if f.startswith(f"{doc_id}-") and f.endswith(".png")),
                      key=lambda f: int(f[len(doc_id) + 1:-4]))
        page_images = [Image.open(f"{img_save_dir}/{f}").convert("RGB") for f in pngs]
    else:
        page_images = convert_from_path(doc_path, dpi=resolution)
    total_image_embeds = torch.Tensor().to(device)
    for idx in range(0, len(page_images), batch_size):
        batch_images = page_images[idx: idx + batch_size]
        batch_images = processor.process_images(batch_images).to(device)
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
        with torch.no_grad():
            image_embeds = model(**batch_images)
        total_image_embeds = torch.cat((total_image_embeds, image_embeds), dim=0)
    torch.save(total_image_embeds, f"{save_dir}/{doc_id}.pt")
    return doc_id, total_image_embeds.shape


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--render_workers", type=int, default=8)
    parser.add_argument("--skip_render", action="store_true")
    parser.add_argument("--max_docs", type=int, default=0, help="smoke: only first N docs")
    parser.add_argument("--doc_filter", type=str, default="", help="smoke: only docs containing this substring")
    args = parser.parse_args()

    device = torch.device(args.device)
    save_dir = f"{ART}/tmp_embs/MMLong"
    img_save_dir = f"{ART}/tmp_imgs/MMLong"
    os.makedirs(save_dir, exist_ok=True)
    os.makedirs(img_save_dir, exist_ok=True)

    documents = sorted(f for f in os.listdir(DOC_DIR) if f.endswith(".pdf"))
    if args.doc_filter:
        documents = [d for d in documents if args.doc_filter in d]
    if args.max_docs:
        documents = documents[:args.max_docs]
    print(f"{len(documents)} documents")

    # ---- Step 1a: render page PNGs at dpi=144 (parallel across docs) ----
    if not args.skip_render:
        tasks = [(f"{DOC_DIR}/{d}", d.replace(".pdf", ""), img_save_dir, 144) for d in documents]
        with Pool(args.render_workers) as pool:
            for doc_id, n in tqdm(pool.imap_unordered(render_doc, tasks), total=len(tasks)):
                print(f"rendered {doc_id}: {n} pages", flush=True)

    # ---- Step 1b: ColPali page embeddings (verbatim logic) ----
    patch_colpali_adapter()
    model = ColPali.from_pretrained(COLPALI_PATH, torch_dtype=torch.bfloat16, device_map=device).eval()
    processor = ColPaliProcessor.from_pretrained(COLPALI_PATH)

    for doc_id in tqdm(documents, desc="Encoding PDFs ..."):
        doc_id = doc_id.replace(".pdf", "")
        if os.path.exists(f"{save_dir}/{doc_id}.pt"):
            print(f"Embeddings for {doc_id} already exists.")
            continue
        doc_id_out, shape = encode_document(model, processor, device,
                                            f"{DOC_DIR}/{doc_id}.pdf", doc_id, save_dir,
                                            batch_size=args.batch_size, img_save_dir=img_save_dir)
        print(f"Save Embeddings {shape} to {save_dir}/{doc_id_out}.pt", flush=True)
