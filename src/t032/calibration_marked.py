"""T032 approved v2 calibration query: visible IDs, real glyphs, white padding.

The original nine coordinate-only probes remain separate.  This module changes
only how three already reviewed real table groups are presented for calibration;
it does not use QA answers, regenerate groups, or learn from confirm documents.
No API calls occur here.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path

import pymupdf as fitz
from PIL import Image, ImageDraw, ImageFont

from src.t032.calibrate import calibration_features, file_sha256, _write_json


def prepare_marked(targets_path, out_dir, artifact_dir, documents_dir, glyph_levels=(4, 8, 16)):
    out_dir, artifact_dir = Path(out_dir), Path(artifact_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    targets = json.loads(Path(targets_path).read_text())
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    marker_font = ImageFont.truetype(font_path, 12)
    colors = {"m0": "#b42318", "m1": "#175cd3", "m2": "#067647"}
    prepared, audits = [], []
    for original_target in targets:
        target = copy.deepcopy(original_target)
        target["bbox"] = list(target["tight_bbox"])
        clip = fitz.Rect(target["bbox"])
        min_font = min(member["font_pt"] for member in target["members"])
        with fitz.open(Path(documents_dir) / target["doc_id"]) as pdf:
            page = pdf[target["page"] - 1]
            for glyph in glyph_levels:
                scale = glyph / min_font
                content_width, content_height = max(1, round(clip.width * scale)), max(1, round(clip.height * scale))
                # Render directly from PDF at high resolution before reducing
                # to the requested *information* resolution; padding preserves
                # its actual glyph height through Qwen's min_pixels rule.
                pixmap = page.get_pixmap(matrix=fitz.Matrix(3, 3), clip=clip, alpha=False)
                content = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
                content = content.resize((content_width, content_height), Image.Resampling.LANCZOS)
                width = math.ceil((content_width + 100) / 32) * 32
                height = math.ceil((content_height + 100) / 32) * 32
                while width * height < 65536:
                    if width < height:
                        width += 32
                    else:
                        height += 32
                left, top = (width - content_width) // 2, (height - content_height) // 2
                canvas = Image.new("RGB", (width, height), "white")
                canvas.paste(content, (left, top))
                draw = ImageDraw.Draw(canvas)
                boxes = {}
                for member in target["members"]:
                    x0, y0, x1, y1 = member["bbox"]
                    box = [left + (x0 - clip.x0) * content_width / clip.width,
                           top + (y0 - clip.y0) * content_height / clip.height,
                           left + (x1 - clip.x0) * content_width / clip.width,
                           top + (y1 - clip.y0) * content_height / clip.height]
                    # Outline stays strictly outside the native text bbox.
                    outline = [box[0] - 2, box[1] - 2, box[2] + 2, box[3] + 2]
                    color = colors[member["id"]]
                    draw.rectangle(outline, outline=color, width=1)
                    if member["id"] == target["column_header_id"]:
                        position = (outline[0], outline[1] - 18)
                        line = (outline[0] + 5, outline[1] - 3, outline[0] + 5, outline[1])
                    elif member["id"] == target["row_label_id"]:
                        position = (outline[0] - 27, outline[1])
                        line = (outline[0] - 7, outline[1] + 5, outline[0], outline[1] + 5)
                    else:
                        position = (outline[2] + 8, outline[3] - 12)
                        line = (outline[2], outline[3] - 5, outline[2] + 6, outline[3] - 5)
                    draw.text(position, member["id"], font=marker_font, fill=color)
                    draw.line(line, fill=color, width=1)
                    boxes[member["id"]] = [round(value, 3) for value in box]
                image_path = artifact_dir / f"{target['group_id']}_marked_{glyph}.png"
                canvas.save(image_path)
                prompt = (
                    "Read the document crop. Three thin colored rectangles mark text regions, with visible marker IDs m0, m1, m2 outside the rectangles. "
                    "Transcribe the original document text inside each rectangle exactly. Do not transcribe the colored marker IDs. "
                    f"The numeric value region is {target['value_id']}. Identify which other marked region is its row label and which is its column header. "
                    'Return only JSON: {"texts":{"m0":"...","m1":"...","m2":"..."},"row_label_id":"...","column_header_id":"..."}. '
                    "Preserve all original words, signs, digits, units and punctuation. If unreadable use an empty string."
                )
                prepared.append(dict(id=f"{target['group_id']}:marked:{glyph}", group_id=target["group_id"],
                    doc_id=target["doc_id"], data_split="dev", geometry_verified=False,
                    calibration_query="v2_visible_member_ids_white_padding", target=target,
                    target_boxes_pixels=boxes, features=calibration_features(target, content_width, content_height,
                        page.rect.width, page.rect.height), image_path=str(image_path.resolve()),
                    width=width, height=height, content_width=content_width, content_height=content_height,
                    content_box=[left, top, left + content_width, top + content_height],
                    requested_min_glyph_px=glyph, image_tokens=width * height // 1024,
                    prompt=prompt, image_sha256=file_sha256(image_path)))
                preview_scale = min(1, 760 / width, 500 / height)
                preview = canvas.resize((round(width * preview_scale), round(height * preview_scale)), Image.Resampling.LANCZOS)
                audit = Image.new("RGB", (800, 550), "white")
                audit_draw = ImageDraw.Draw(audit)
                audit_draw.text((5, 5), f"{target['doc_id']} p{target['page']} / glyph {glyph}px", font=marker_font, fill="black")
                audit.paste(preview, (5, 35))
                audits.append(audit)
    (out_dir / "prepared.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in prepared))
    _write_json(out_dir / "targets.json", targets)
    sheet = Image.new("RGB", (2400, 550 * len(targets)), "white")
    for index, audit in enumerate(audits):
        sheet.paste(audit, ((index % 3) * 800, (index // 3) * 550))
    sheet_path = artifact_dir / "audit_contact.png"
    sheet.save(sheet_path)
    _write_json(out_dir / "prepare_summary.json", dict(version="v2_marked_tight_crop", requests=len(prepared),
        groups=[target["group_id"] for target in targets], artifacts=str(artifact_dir.resolve()),
        audit_contact=str(sheet_path.resolve()), source_targets=str(Path(targets_path).resolve()),
        glyph_levels=list(glyph_levels), visual_approval_required=True,
        relation_scope="Same-page table exact transcription and row/column identification only",
        no_qa_answers_or_confirm_used=True, processor_resize_avoided="All canvases are multiples of 32 and at least 65536 pixels"))
    return prepared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--artifact-dir", required=True)
    parser.add_argument("--documents-dir", default="data/MMLongBench/documents")
    args = parser.parse_args()
    rows = prepare_marked(args.targets, args.out_dir, args.artifact_dir, args.documents_dir)
    print(json.dumps(dict(prepared=len(rows))))


if __name__ == "__main__":
    main()
