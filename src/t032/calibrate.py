"""T032: document-isolated calibration of joint visual readability.

This is a small CPU logistic model, not a trained document reader.  Its labels
are exact, auditable transcription of real PDF regions at several resolutions.
Only train/dev documents may contribute labels.  The confirm cohort is never
used for fitting or selecting hyperparameters.  The default geometric prior is
explicitly marked as such and must not be reported as a learned method.

Public interface: ``ReadabilityModel(features) -> float`` and JSON containing
``feature_names``, ``coef``, ``intercept``, ``kind``, ``calibration_id``.
There is deliberately no torch/transformers import and no model/API action on
import.  API collection is a separate explicit CLI command.
"""
from __future__ import annotations

import argparse
import base64
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import time
import unicodedata

import numpy as np

FEATURE_NAMES = (
    "min_glyph_px", "mean_glyph_px", "coverage", "n_members", "mean_link_distance",
)
SCHEMA_VERSION = "t032_joint_readability_v1"


def _sigmoid(value):
    return 1.0 / (1.0 + np.exp(-np.clip(value, -40, 40)))


def _read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def _write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _features(values):
    array = np.array([float(values[name]) for name in FEATURE_NAMES], dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("Readability features must be finite")
    if min(array) < 0 or not 0 <= values["coverage"] <= 1:
        raise ValueError("Nonnegative features and 0 <= coverage <= 1 required")
    return array


@dataclass
class ReadabilityModel:
    coef: list[float]
    intercept: float
    kind: str = "calibrated_logistic"
    calibration_id: str = ""
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        if len(self.coef) != len(FEATURE_NAMES):
            raise ValueError(f"Expected {len(FEATURE_NAMES)} readability coefficients")
        if not np.isfinite(self.coef + [self.intercept]).all():
            raise ValueError("Nonfinite readability model")

    def predict(self, features):
        values = _features(features)
        # The event is that *all* group members are present and readable.
        # Partial coverage cannot satisfy it, independently of the classifier.
        if features["coverage"] < 1 - 1e-9:
            return 0.0
        return float(_sigmoid(np.dot(values, self.coef) + self.intercept))

    __call__ = predict

    def to_dict(self):
        return dict(schema=SCHEMA_VERSION, feature_names=list(FEATURE_NAMES),
                    coef=self.coef, intercept=self.intercept, kind=self.kind,
                    calibration_id=self.calibration_id, requires_full_coverage=True,
                    metadata=self.metadata)

    @classmethod
    def from_dict(cls, payload):
        if tuple(payload.get("feature_names", ())) != FEATURE_NAMES:
            raise ValueError("Readability feature schema mismatch")
        return cls(list(payload["coef"]), float(payload["intercept"]),
                   payload["kind"], payload.get("calibration_id", ""),
                   payload.get("metadata", {}))

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text()))


def get_readability_model(path=None):
    if path:
        return ReadabilityModel.load(path)
    return ReadabilityModel(
        [0.25, 0.06, 3.0, -0.12, -0.5], -4.5,
        kind="geometry_prior_not_learned", calibration_id="unfitted_v1",
        metadata={"warning": "Unfitted geometric prior; no empirical calibration claim"},
    )


def _fit_coefficients(rows, l2=1.0, iterations=2500):
    """Fixed-regularization, monotone logistic regression; no search on confirm.

    Every document has equal total weight.  Features are standardized only
    during optimization and the scale is folded back into exported raw-feature
    coefficients, so allocation can consume the plain JSON model.
    """
    x = np.stack([_features(row["features"]) for row in rows])
    y = np.array([int(row["label"]) for row in rows], dtype=float)
    if len(set(y)) != 2:
        raise ValueError("Both joint-read success and failure labels are needed")
    counts = Counter(row["doc_id"] for row in rows)
    weights = np.array([1.0 / counts[row["doc_id"]] for row in rows])
    weights /= weights.sum()
    mean = np.average(x, axis=0, weights=weights)
    scale = np.sqrt(np.average((x - mean) ** 2, axis=0, weights=weights))
    scale[scale < 1e-8] = 1.0
    z = (x - mean) / scale
    design = np.column_stack([np.ones(len(rows)), z])
    coefficients = np.zeros(design.shape[1])
    positive = float(np.dot(weights, y))
    coefficients[0] = math.log(positive / (1 - positive))
    # More readable pixels/coverage cannot hurt; more dependencies/distance
    # cannot help.  This makes resolution benefit curves monotone by design.
    signs = np.array([1, 1, 1, -1, -1], dtype=float)
    penalty = float(l2) / len(rows)
    lipschitz = 0.25 * np.linalg.norm(design * np.sqrt(weights[:, None]), 2) ** 2 + penalty
    step = 1 / max(lipschitz, 1e-6)
    for iteration in range(iterations):
        probability = _sigmoid(design @ coefficients)
        gradient = design.T @ (weights * (probability - y))
        gradient[1:] += penalty * coefficients[1:]
        next_coefficients = coefficients - step * gradient
        next_coefficients[1:] = signs * np.maximum(0, signs * next_coefficients[1:])
        if np.max(np.abs(next_coefficients - coefficients)) < 1e-9:
            coefficients = next_coefficients
            break
        coefficients = next_coefficients
    raw_coef = coefficients[1:] / scale
    intercept = coefficients[0] - np.dot(raw_coef, mean)
    return ReadabilityModel(raw_coef.tolist(), float(intercept)), iteration + 1


def _metrics(rows, probabilities):
    y = np.array([int(row["label"]) for row in rows], dtype=float)
    p = np.clip(np.array(probabilities), 1e-8, 1 - 1e-8)
    return dict(n=len(rows), joint_successes=int(y.sum()),
                brier=float(np.mean((p - y) ** 2)),
                log_loss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))))


def fit_readability(rows, *, allowed_doc_ids, forbidden_doc_ids=(), l2=1.0):
    """Fit auditable train/dev transcription labels with a document guard."""
    if not rows:
        raise ValueError("No calibration rows")
    allowed = set(allowed_doc_ids)
    forbidden = set(forbidden_doc_ids)
    docs = {row["doc_id"] for row in rows}
    if not docs <= allowed or docs & forbidden:
        raise ValueError(f"Calibration document leakage: {sorted((docs - allowed) | (docs & forbidden))}")
    for row in rows:
        if row.get("data_split") not in {"dev", "train"}:
            raise ValueError("Only explicitly marked train/dev calibration rows may be fitted")
        if row.get("label") not in (0, 1):
            raise ValueError("Calibration label must be binary")
        if row.get("label_source") != "exact_native_text_and_geometry" or not row.get("geometry_verified"):
            raise ValueError("Native-text labels with verified group geometry required")
        if row["features"]["coverage"] != 1:
            raise ValueError("Fit only complete real evidence groups; partial coverage is a hard constraint")
    model, iterations = _fit_coefficients(rows, l2=l2)
    # Cross-document probes are diagnostics only.  They never select l2,
    # features, thresholds, or iteration count.
    held_out = []
    skipped = []
    for doc in sorted(docs):
        train = [row for row in rows if row["doc_id"] != doc]
        probe = [row for row in rows if row["doc_id"] == doc]
        if len({row["label"] for row in train}) < 2:
            skipped.append(doc)
            continue
        probe_model, _ = _fit_coefficients(train, l2=l2)
        held_out.extend(dict(id=row["id"], doc_id=doc, label=row["label"],
                             probability=probe_model(row["features"])) for row in probe)
    model.calibration_id = "real_dev_" + _digest(rows)[:16]
    feature_ranges = {name: [min(float(row["features"][name]) for row in rows),
                             max(float(row["features"][name]) for row in rows)]
                      for name in FEATURE_NAMES}
    model.metadata = dict(
        calibration_kind="small_real_document_transcription_probe",
        n=len(rows), documents=sorted(docs), training_data_sha256=_digest(rows),
        l2=l2, optimization_iterations=iterations,
        monotone_signs=[1, 1, 1, -1, -1],
        hyperparameter_search=False, document_equal_weight=True,
        feature_ranges=feature_ranges,
        constant_features=[name for name, (low, high) in feature_ranges.items() if abs(high - low) < 1e-8],
        label_counts=dict(Counter(str(row["label"]) for row in rows)),
        training_metrics=_metrics(rows, [model(row["features"]) for row in rows]),
        leave_one_document_out=_metrics(held_out, [row["probability"] for row in held_out]) if held_out else None,
        leave_one_document_out_predictions=held_out, skipped_document_folds=skipped,
        limitations=["Small local calibration, not a generalization claim", "Labels measure complete exact transcription plus specified header relations"],
    )
    return model


def resolution_curve(model, base_features, scales):
    """Audit predictions under proportional resizing with fixed group layout."""
    rows = []
    for scale in scales:
        if scale <= 0:
            raise ValueError("Resolution scales must be positive")
        features = dict(base_features)
        for name in ("min_glyph_px", "mean_glyph_px"):
            features[name] *= scale
        rows.append(dict(scale=scale, relative_pixels=scale ** 2,
                         features=features, probability=model(features)))
    return rows


def normalize_transcription(value):
    # Ignore rendering-only whitespace and common Unicode presentation variants.
    # Punctuation, signs, decimal points, units, and digits remain significant.
    value = unicodedata.normalize("NFKC", str(value)).replace("\u2212", "-")
    return re.sub(r"\s+", " ", value).strip()


def transcription_label(target, response):
    """Strict exact text/relationship label; never an LLM subjective judge."""
    try:
        if isinstance(response, str):
            raw = response.strip()
            if raw.startswith("```"):
                raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw)
            response = json.loads(raw)
        observed = response["texts"]
        matches = {
            member["id"]: normalize_transcription(observed.get(member["id"], "")) == normalize_transcription(member["text"])
            for member in target["members"]
        }
        relation_matches = {
            key: response.get(key) == target[key]
            for key in ("row_label_id", "column_header_id")
        }
        all_text_correct = all(matches.values())
        relations_correct = all(relation_matches.values())
        label = int(all_text_correct and relations_correct)
        return dict(label=label, member_matches=matches, relation_matches=relation_matches,
                    all_text_correct=all_text_correct, relations_correct=relations_correct,
                    parsed=response, parse_error=None)
    except (TypeError, ValueError, KeyError) as error:
        return dict(label=0, member_matches={}, relation_matches={}, parsed=None,
                    all_text_correct=False, relations_correct=False,
                    parse_error=f"{type(error).__name__}: {error}")


def _bbox_union(boxes):
    return [min(box[0] for box in boxes), min(box[1] for box in boxes),
            max(box[2] for box in boxes), max(box[3] for box in boxes)]


def find_native_table_group(page, scope=None):
    """Choose a short, inspectable row/value/header group using native words.

    The geometry proves row and column alignment, not semantic correctness.
    Preparation therefore requires a separate visual approval before fitting.
    The output contains original words and bboxes so that approval is auditable.
    """
    from src.t032.regions import _native_words
    words = [word for word in _native_words(page) if len(word["text"]) < 50]
    numeric = re.compile(r"^[\-$€£]?[([]?\d[\d,.%:()+−-]*[)\]]?$", re.U)
    def inside(word, box):
        wx = (word["bbox"][0] + word["bbox"][2]) / 2
        wy = (word["bbox"][1] + word["bbox"][3]) / 2
        return box[0] <= wx <= box[2] and box[1] <= wy <= box[3]
    candidates = []
    for value in words:
        if not numeric.match(value["text"]):
            continue
        if scope and not inside(value, scope["table_body"]):
            continue
        box = value["bbox"]
        height = box[3] - box[1]
        cy = (box[1] + box[3]) / 2
        row = [word for word in words if abs((word["bbox"][1] + word["bbox"][3]) / 2 - cy) < max(2, height * .6)]
        numbers = [word for word in row if numeric.match(word["text"])]
        if len(numbers) < (1 if scope else 2):
            continue
        first_number_x = min(word["bbox"][0] for word in numbers)
        labels = sorted([word for word in row if word["bbox"][2] < first_number_x - 2
                         and re.search(r"[A-Za-z]", word["text"])
                         and (not scope or word["bbox"][0] >= scope["row_labels"][0] - 1)],
                        key=lambda word: (round(word["bbox"][1], 1), word["bbox"][0]))
        if not labels or len(labels) > 10:
            continue
        label_text = " ".join(word["text"] for word in labels)
        if len(label_text) > 65:
            continue
        cx = (box[0] + box[2]) / 2
        headers = [word for word in words if 2 < box[1] - word["bbox"][3] < 100
                   and (re.search(r"[A-Za-z]", word["text"]) or re.fullmatch(r"(?:19|20)\d{2}", word["text"]))
                   and (not scope or inside(word, scope["table_header"]))
                   and word["bbox"][0] - 4 <= cx <= word["bbox"][2] + 4]
        if not headers:
            continue
        header = min(headers, key=lambda word: box[1] - word["bbox"][3])
        label = dict(text=label_text, bbox=_bbox_union([word["bbox"] for word in labels]),
                     font_pt=min(word["font_pt"] for word in labels))
        members = [dict(value, role="value"), dict(label, role="row_label"), dict(header, role="column_header")]
        # Stable ID ordering prevents role names from revealing the relation.
        members.sort(key=lambda member: (member["bbox"][1], member["bbox"][0]))
        for index, member in enumerate(members):
            member["id"] = f"m{index}"
            member["font_pt"] = float(member["font_pt"])
        union = _bbox_union([member["bbox"] for member in members])
        if union[2] - union[0] < 80 or union[3] - union[1] > 150:
            continue
        target = dict(members=members, bbox=union,
                      value_id=next(member["id"] for member in members if member["role"] == "value"),
                      row_label_id=next(member["id"] for member in members if member["role"] == "row_label"),
                      column_header_id=next(member["id"] for member in members if member["role"] == "column_header"),
                      geometry_check="native_word_same_row_and_column_alignment",
                      geometry_verified=False)
        candidates.append((len(numbers), -len(label_text), _digest(target), target))
    return max(candidates, key=lambda candidate: candidate[:3])[-1] if candidates else None


def _shape_for_glyph(bbox, minimum_font, glyph_px):
    width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
    scale = glyph_px / minimum_font
    # Qwen3.5's vision merge factor is 32; its minimum is 65536 pixels.
    out_width = max(32, round(width * scale / 32) * 32)
    out_height = max(32, round(height * scale / 32) * 32)
    while out_width * out_height < 65536:
        if out_width / out_height < width / height:
            out_width += 32
        else:
            out_height += 32
    return out_width, out_height


def calibration_features(target, width, height, page_width, page_height):
    from src.t032.regions import geometry_features
    union = target["bbox"]
    scale = min(width / (union[2] - union[0]), height / (union[3] - union[1]))
    group = dict(members=[member["id"] for member in target["members"]], anchor=target["value_id"])
    members = [dict(member, page=target.get("page", 1), page_size=[page_width, page_height])
               for member in target["members"]]
    options = {member["id"]: dict(glyph_px=member["font_pt"] * scale) for member in members}
    return geometry_features(group, members, options)


def _calibration_context(target, page_width, page_height, lowest_glyph):
    """Expand context so Qwen's min_pixels does not erase the low-res probe."""
    box = list(target["bbox"])
    minimum_font = min(member["font_pt"] for member in target["members"])
    scale = lowest_glyph / minimum_font
    min_source_area = 65536 / scale ** 2
    for _ in range(80):
        if (box[2] - box[0]) * (box[3] - box[1]) >= min_source_area:
            break
        old = list(box)
        box = [max(0, box[0] - 12), max(0, box[1] - 12),
               min(page_width, box[2] + 12), min(page_height, box[3] + 12)]
        if box == old:
            break
    return box


def prepare_calibration(cohort_path, out_dir, documents_dir, glyph_levels=(4, 8, 16)):
    import pymupdf as fitz
    from PIL import Image, ImageDraw
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = Path(cohort_path)
    cohort = _read_jsonl(source) if source.suffix == ".jsonl" else json.loads(source.read_text())
    if isinstance(cohort, dict):
        cohort = cohort.get("cases", cohort.get("samples", cohort.get("rows", cohort.get("dev", []))))
        cohort = [row for row in cohort if row.get("split", "dev") == "dev"]
    by_doc = {}
    for row in cohort:
        doc = row.get("doc_id", row.get("input", {}).get("doc_id"))
        if not doc:
            raise ValueError("Cohort rows need doc_id")
        if row.get("split", row.get("data_split", "dev")) != "dev":
            raise ValueError("Prepare accepts only the dev cohort")
        by_doc.setdefault(doc, []).append(row)
    prepared, skipped, targets = [], [], []
    for doc in sorted(by_doc):
        with fitz.open(Path(documents_dir) / doc) as pdf:
            # Search only pages selected by the frozen baseline when supplied.
            selected = set()
            for row in by_doc[doc]:
                selected.update(row.get("pages_for_qa", row.get("selected_pages", row.get("pages", []))))
            pages = sorted(selected) if selected else list(range(1, len(pdf) + 1))
            found = None
            scopes_by_page = {}
            has_candidates = False
            for row in by_doc[doc]:
                if row.get("candidate_path"):
                    has_candidates = True
                    candidate = json.loads(Path(row["candidate_path"]).read_text())
                    regions = {region["id"]: region for region in candidate["regions"]}
                    for group in candidate["groups"]:
                        group_regions = [regions[mid] for mid in group["members"]]
                        scope = {region["role"]: region["bbox"] for region in group_regions
                                 if region["role"] in {"table_body", "table_header", "row_labels"}}
                        # Large header bands from heuristic table splitting
                        # often contain prose.  Keep calibration conservative.
                        if len(scope) == 3 and scope["table_header"][3] - scope["table_header"][1] <= 80:
                            scopes_by_page.setdefault(group["page"], []).append(scope)
            for page_number in pages:
                if 1 <= page_number <= len(pdf):
                    scopes = scopes_by_page.get(page_number, []) if has_candidates else [None]
                    for scope in scopes:
                        target = find_native_table_group(pdf[page_number - 1], scope)
                        if target:
                            found = page_number, target
                            break
                    if found:
                        break
            if not found:
                skipped.append(dict(doc_id=doc, reason="No native table group with short aligned text found"))
                continue
            page_number, target = found
            page = pdf[page_number - 1]
            # Small margin is included in both rendering and feature scale.
            target["bbox"] = [max(0, target["bbox"][0] - 4), max(0, target["bbox"][1] - 4),
                              min(page.rect.width, target["bbox"][2] + 4), min(page.rect.height, target["bbox"][3] + 4)]
            target["tight_bbox"] = list(target["bbox"])
            target["bbox"] = _calibration_context(target, page.rect.width, page.rect.height, min(glyph_levels))
            group_id = _digest(dict(doc=doc, page=page_number, target=target))[:16]
            target.update(group_id=group_id, doc_id=doc, page=page_number,
                          page_size=[page.rect.width, page.rect.height])
            targets.append(target)
            for glyph in glyph_levels:
                width, height = _shape_for_glyph(target["bbox"], min(member["font_pt"] for member in target["members"]), glyph)
                clip = fitz.Rect(target["bbox"])
                pixmap = page.get_pixmap(matrix=fitz.Matrix(width / clip.width, height / clip.height), clip=clip, alpha=False)
                image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
                image = image.resize((width, height), Image.Resampling.LANCZOS)
                image_path = out_dir / "images" / f"{group_id}_{glyph}.png"
                image_path.parent.mkdir(parents=True, exist_ok=True)
                image.save(image_path)
                boxes = {}
                for member in target["members"]:
                    box = member["bbox"]
                    boxes[member["id"]] = [round(1000 * (box[0] - clip.x0) / clip.width),
                                            round(1000 * (box[1] - clip.y0) / clip.height),
                                            round(1000 * (box[2] - clip.x0) / clip.width),
                                            round(1000 * (box[3] - clip.y0) / clip.height)]
                prompt = (
                    "Read only the supplied document crop. Boxes use [left,top,right,bottom] coordinates on a 0..1000 scale. "
                    f"For every box, transcribe its full visible text exactly: {json.dumps(boxes)}. "
                    f"The numeric value is in {target['value_id']}. Identify which other box is its row label and which is its column header. "
                    "Return only JSON: {\"texts\":{\"m0\":\"...\",\"m1\":\"...\",\"m2\":\"...\"},"
                    "\"row_label_id\":\"...\",\"column_header_id\":\"...\"}. "
                    "Preserve signs, digits, units and punctuation. If unreadable, use an empty string."
                )
                prepared.append(dict(id=f"{group_id}:{glyph}", doc_id=doc, group_id=group_id,
                    data_split="dev", geometry_verified=False, target=target, target_boxes=boxes,
                    features=calibration_features(target, width, height, page.rect.width, page.rect.height),
                    image_path=str(image_path.resolve()), width=width, height=height,
                    requested_min_glyph_px=glyph, image_tokens=width * height // 1024, prompt=prompt))
            # Human-readable high-resolution audit, never sent to the reader.
            clip = fitz.Rect(target["bbox"])
            audit = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=clip, alpha=False)
            audit_image = Image.frombytes("RGB", (audit.width, audit.height), audit.samples)
            draw = ImageDraw.Draw(audit_image)
            for member in target["members"]:
                box = member["bbox"]
                scaled = [(box[0] - clip.x0) * 2, (box[1] - clip.y0) * 2,
                          (box[2] - clip.x0) * 2, (box[3] - clip.y0) * 2]
                draw.rectangle(scaled, outline="red", width=2)
                draw.text((scaled[0], max(0, scaled[1] - 12)), member["id"], fill="blue")
            audit_image.save(out_dir / "images" / f"{group_id}_audit.png")
    (out_dir / "prepared.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in prepared))
    _write_json(out_dir / "targets.json", targets)
    _write_json(out_dir / "prepare_summary.json", dict(schema=SCHEMA_VERSION, documents=len(by_doc),
        prepared_documents=len(targets), requests=len(prepared), skipped=skipped, source=str(source.resolve()),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(), glyph_levels=list(glyph_levels),
        visual_approval_required=True, notes="Native text is supervision only; no target text enters public reader prompts"))
    return prepared


def freeze_calibration(prepared_path, out_path, protocol_path, cohort_path, confirm_path, approved_groups):
    """Record source/data/approval hashes before the first calibration request."""
    rows = _read_jsonl(prepared_path)
    approved = set(approved_groups)
    if {row["group_id"] for row in rows} != approved:
        raise ValueError("Every prepared group must have explicit visual approval")
    out_path = Path(out_path)
    if out_path.exists():
        raise FileExistsError(f"Calibration freeze already exists: {out_path}")
    def cohort_rows(path):
        path = Path(path)
        raw = _read_jsonl(path) if path.suffix == ".jsonl" else json.loads(path.read_text())
        return raw.get("cases", raw) if isinstance(raw, dict) else raw
    def document_ids(path):
        return {row.get("doc_id", row.get("input", {}).get("doc_id")) for row in cohort_rows(path)}
    dev_docs = document_ids(cohort_path)
    confirm_docs = document_ids(confirm_path)
    train_docs = {row["doc_id"] for row in rows}
    if not train_docs <= dev_docs or dev_docs & confirm_docs:
        raise ValueError("Document isolation failed")
    root = Path(__file__).resolve().parents[2]
    source_paths = [Path(__file__), root / "src/t032/regions.py", Path(protocol_path),
                    root / "research/baselines/sd_docmemo_summary_v1.json"]
    source_files = {str(path.resolve()): file_sha256(path) for path in source_paths}
    data_paths = [Path(prepared_path), Path(cohort_path), Path(confirm_path)]
    image_paths = {Path(row["image_path"]) for row in rows}
    pdf_paths = {root / "data/MMLongBench/documents" / doc for doc in train_docs}
    data_files = {str(path.resolve()): file_sha256(path) for path in set(data_paths) | image_paths | pdf_paths}
    freeze = dict(schema=SCHEMA_VERSION, created_unix=time.time(), approved_group_ids=sorted(approved),
        approved_by="parent_agent_visual_review", calibration_documents=sorted(train_docs),
        allowed_dev_documents=sorted(dev_docs), forbidden_confirm_documents=sorted(confirm_docs),
        dev_confirm_document_disjoint=True, source_files=source_files, data_files=data_files,
        prepared_ids=[row["id"] for row in rows], request_cap=24, planned_requests=len(rows),
        scope="Narrow real-table exact transcription and row/column identification calibration")
    _write_json(out_path, freeze)
    return freeze


def collect_calibration(prepared_path, out_path, endpoint, model, approved_groups=(), max_calls=24, freeze_path=None):
    """At most max_calls, resumable, no retries; native target stays local."""
    import httpx
    prepared = _read_jsonl(prepared_path)
    if len(prepared) > max_calls:
        raise ValueError(f"Prepared {len(prepared)} requests exceed fixed cap {max_calls}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = _read_jsonl(out_path) if out_path.exists() else []
    complete = {row["id"] for row in existing}
    approved = set(approved_groups)
    freeze_path = Path(freeze_path) if freeze_path else out_path.parent / "freeze.json"
    freeze = json.loads(freeze_path.read_text())
    if set(freeze["approved_group_ids"]) != approved:
        raise ValueError("Approval differs from frozen calibration data")
    if [row["id"] for row in prepared] != freeze["prepared_ids"]:
        raise ValueError("Calibration request IDs changed after freeze")
    if max_calls != freeze["request_cap"]:
        raise ValueError("Request cap differs from frozen calibration plan")
    for path, expected in {**freeze["source_files"], **freeze["data_files"]}.items():
        if file_sha256(path) != expected:
            raise ValueError(f"Calibration source/data changed after freeze: {path}")
    journal_path = out_path.with_suffix(".requests.jsonl")
    journal = _read_jsonl(journal_path) if journal_path.exists() else []
    starts = {entry["id"] for entry in journal if entry["event"] == "request_start"}
    ends = {entry["id"] for entry in journal if entry["event"] == "request_end"}
    pending = starts - ends
    if pending:
        raise RuntimeError(f"Unresolved calibration requests; manual reconciliation required, no automatic resubmission: {sorted(pending)}")
    if len(starts) > max_calls:
        raise ValueError("Durable calibration journal already exceeds the request cap")
    def journal_append(value):
        import os
        with journal_path.open("a") as stream:
            stream.write(json.dumps(value, ensure_ascii=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
    with httpx.Client(timeout=600, trust_env=False) as client:
        for row in prepared:
            if row["id"] in complete:
                continue
            if row["id"] in ends:
                raise RuntimeError(f"Journal records completed request but its label row is missing: {row['id']}")
            if row["group_id"] not in approved:
                raise ValueError(f"Group must be visually approved before any reader request: {row['group_id']}")
            if len(starts) >= max_calls:
                raise RuntimeError("Calibration request cap exhausted")
            encoded = base64.b64encode(Path(row["image_path"]).read_bytes()).decode()
            body = dict(model=model, messages=[dict(role="user", content=[
                dict(type="image_url", image_url=dict(url="data:image/png;base64," + encoded)),
                dict(type="text", text=row["prompt"]),
            ])], temperature=0, max_tokens=512, seed=20261024,
                chat_template_kwargs={"enable_thinking": False})
            start = time.time()
            request_sha256 = _digest(body)
            journal_append(dict(event="request_start", id=row["id"], request_sha256=request_sha256,
                                timestamp=start, status="pending", endpoint=endpoint, model=model))
            starts.add(row["id"])
            raw, response, status_code, usage = None, "", None, None
            try:
                result = client.post(endpoint.rstrip("/") + "/chat/completions", json=body)
                status_code = result.status_code
                try:
                    raw = result.json()
                except ValueError:
                    raw = dict(raw_body=result.text)
                usage = raw.get("usage") if isinstance(raw, dict) else None
                result.raise_for_status()
                response = raw["choices"][0]["message"]["content"]
                label = transcription_label(row["target"], response)
                finish_reason = raw["choices"][0].get("finish_reason")
                error = None if finish_reason == "stop" else f"Incomplete output: finish_reason={finish_reason}"
            except Exception as exception:
                label = dict(label=None, parse_error="Request failed", member_matches={}, relation_matches={},
                             all_text_correct=None, relations_correct=None)
                error = f"{type(exception).__name__}: {exception}"
            output = dict(row, **label, response=response, response_raw=raw, error=error,
                label_source="exact_native_text_and_geometry", geometry_verified=row["group_id"] in approved,
                request_sha256=request_sha256, elapsed_seconds=time.time() - start,
                status_code=status_code, usage=usage)
            with out_path.open("a") as stream:
                import os
                stream.write(json.dumps(output, ensure_ascii=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            journal_append(dict(event="request_end", id=row["id"], request_sha256=request_sha256,
                                timestamp=time.time(), status="success" if error is None else "error",
                                status_code=status_code, usage=usage, error=error))
            print(json.dumps(dict(id=row["id"], label=label["label"], error=error)), flush=True)
    return _read_jsonl(out_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--cohort", required=True)
    prepare.add_argument("--out-dir", required=True)
    prepare.add_argument("--documents-dir", default="data/MMLongBench/documents")
    prepare.add_argument("--glyph-levels", nargs="+", type=float, default=[4, 8, 16])
    collect = commands.add_parser("collect")
    collect.add_argument("--prepared", required=True)
    collect.add_argument("--out", required=True)
    collect.add_argument("--endpoint", default="http://127.0.0.1:8032/v1")
    collect.add_argument("--model", default="docmemo-model")
    collect.add_argument("--approved-groups", nargs="*", default=[])
    collect.add_argument("--max-calls", type=int, default=24)
    collect.add_argument("--freeze")
    freeze = commands.add_parser("freeze")
    freeze.add_argument("--prepared", required=True)
    freeze.add_argument("--out", required=True)
    freeze.add_argument("--protocol", required=True)
    freeze.add_argument("--cohort", required=True)
    freeze.add_argument("--confirm-cohort", required=True)
    freeze.add_argument("--approved-groups", nargs="+", required=True)
    fit = commands.add_parser("fit")
    fit.add_argument("--labels", required=True)
    fit.add_argument("--allowed-docs", required=True, help="JSON list of train/dev document IDs")
    fit.add_argument("--forbidden-docs", help="JSON list of confirm document IDs")
    fit.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        rows = prepare_calibration(args.cohort, args.out_dir, args.documents_dir, args.glyph_levels)
        print(json.dumps(dict(prepared=len(rows))))
    elif args.command == "collect":
        collect_calibration(args.prepared, args.out, args.endpoint, args.model,
                            args.approved_groups, args.max_calls, args.freeze)
    elif args.command == "freeze":
        frozen = freeze_calibration(args.prepared, args.out, args.protocol, args.cohort,
                                   args.confirm_cohort, args.approved_groups)
        print(json.dumps(dict(request_cap=frozen["request_cap"], groups=frozen["approved_group_ids"])))
    else:
        rows = _read_jsonl(args.labels)
        # Transport failures are not visual-readability observations.
        rows = [row for row in rows if row.get("error") is None and row.get("geometry_verified")]
        model = fit_readability(rows, allowed_doc_ids=json.loads(Path(args.allowed_docs).read_text()),
            forbidden_doc_ids=json.loads(Path(args.forbidden_docs).read_text()) if args.forbidden_docs else ())
        _write_json(args.out, model.to_dict())
        print(json.dumps(model.metadata, ensure_ascii=False))


if __name__ == "__main__":
    main()
