"""Controlled evidence ablations and counterfactual header competition."""

import copy
import re

from src.t091 import acquire, common, identify


def _rebuild(doc, groups):
    parts = sorted(groups)
    meta = {part: common._part_meta(groups[part]) for part in parts}
    return doc | {"groups": {part: groups[part] for part in parts}, "parts": parts, "meta": meta}


def drop_kinds(doc, kinds):
    groups = {part: views for part, views in doc["groups"].items()
              if views[0].get("kind") not in kinds}
    return _rebuild(doc, groups)


def _role_cell_text(doc, role):
    wanted = re.sub(r"\s+", " ", role.strip().casefold())
    for part in doc["parts"]:
        for view in doc["groups"][part]:
            for row in view.get("rows") or []:
                for cell in row.get("cells", []):
                    text = re.sub(r"\s+", " ", cell.get("text", "").strip().casefold())
                    if text == wanted:
                        return cell["text"], list(cell["box"]), view
    return role, None, None


def inject_competitor(doc):
    """Add a synthetic same-page header row that aligns each role with the wrong value."""
    target = doc["case"]["target_part"]
    numeric = [cell for cell in doc["case"]["row"]["cells"] if cell.get("value") is not None]
    if len(numeric) != 2:
        return None
    base = None
    for part in doc["parts"]:
        for view in doc["groups"][part]:
            if view.get("rows"):
                base = view
                break
        if base:
            break
    header_y = base["rows"][0]["bbox"][1] if base and base.get("rows") else doc["case"]["row"]["bbox"][1] - 20
    cells = []
    for index, role in enumerate(doc["case"]["roles"]):
        text, box, _ = _role_cell_text(doc, role)
        other = numeric[1 - index]["box"]
        x = (other[0] + other[2]) / 2
        wrong = [x - 5, header_y, x + 5, header_y + 9]
        cells.append({"id": f"INJ-{index}-true", "text": text, "box": box or wrong})
        cells.append({"id": f"INJ-{index}-wrong", "text": text, "box": wrong})
    view = {
        "id": "INJECTED-competitor",
        "part_id": "INJECTED",
        "page": doc["case"]["row"]["page"],
        "kind": "local_header",
        "table_match": True,
        "caption_number": target.get("caption_number"),
        "part_bbox": list(target["bbox"]),
        "bbox": [target["bbox"][0], header_y - 2, target["bbox"][2], header_y + 11],
        "read_bbox": [target["bbox"][0], header_y - 2, target["bbox"][2], header_y + 11],
        "words": sum(len(cell["text"].split()) for cell in cells),
        "rows": [{"bbox": [target["bbox"][0], header_y, target["bbox"][2], header_y + 9],
                  "cells": cells}],
        "reader_mode": "synthetic_competitor",
    }
    groups = copy.deepcopy(doc["groups"])
    groups["INJECTED"] = [view]
    return _rebuild(doc, groups)


def run_masked(doc, tau):
    rows = []
    for dropped in ((), ("local_header",), ("earlier_header",)):
        masked = _rebuild(doc, {part: views for part, views in doc["groups"].items()
                                if views[0].get("kind") not in dropped})
        if not masked["parts"]:
            continue
        for name, record in (
            ("full", acquire.full(masked)),
            ("cert_stop", acquire.certificate_stop(masked, tau, "upstream")),
            ("fixed_1", acquire.fixed(masked, 1)),
        ):
            rows.append({"id": doc["id"], "stratum": doc["stratum"], "stress": "masked",
                         "dropped": list(dropped), "policy": name, **record})
    return rows


def run_injection(doc, tau):
    injected = inject_competitor(doc)
    if injected is None:
        return []
    rows = []
    for name, record in (
        ("full", acquire.full(injected)),
        ("cert_stop_upstream", acquire.certificate_stop(injected, tau, "upstream")),
        ("cert_stop_local", acquire.certificate_stop(injected, tau, "local")),
        ("fixed_1", acquire.fixed(injected, 1)),
    ):
        rows.append({"id": doc["id"], "stratum": doc["stratum"], "stress": "competitor",
                     "policy": name, **record})
    return rows


def natural_distractors(doc):
    """Later-page readable headers that exactly repeat a queried role."""
    roles = {re.sub(r"\s+", " ", role.strip().casefold()) for role in doc["case"]["roles"]}
    row_page = doc["case"]["row"]["page"]
    hits = []
    for part in doc["parts"]:
        view = doc["groups"][part][0]
        if view["page"] <= row_page:
            continue
        for header_row in view.get("rows") or []:
            for cell in header_row.get("cells", []):
                text = re.sub(r"\s+", " ", cell.get("text", "").strip().casefold())
                if text in roles:
                    hits.append({"part_id": part, "page": view["page"], "text": cell.get("text")})
    return hits


def run_natural(doc, tau):
    hits = natural_distractors(doc)
    if not hits:
        return []
    rows = []
    for name, record in (
        ("full", acquire.full(doc)),
        ("cert_stop_upstream", acquire.certificate_stop(doc, tau, "upstream")),
        ("fixed_1", acquire.fixed(doc, 1)),
    ):
        rows.append({"id": doc["id"], "stratum": doc["stratum"], "stress": "natural_distractor",
                     "distractors": hits, "policy": name, **record})
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row.get("stress"), tuple(row.get("dropped", ())) if row.get("dropped") is not None else None)
        groups.setdefault(key, []).append(row)
    summary = []
    for (kind, dropped), subset in sorted(groups.items(), key=lambda item: (item[0][0], item[0][1] or ())):
        for policy in sorted({row["policy"] for row in subset}):
            arm = [row for row in subset if row["policy"] == policy]
            summary.append({
                "stress": kind,
                "dropped": list(dropped) if dropped is not None else None,
                "policy": policy,
                "n": len(arm),
                "strict": sum(row["strict"] for row in arm),
                "mean_cost": round(sum(row["cost"] for row in arm) / len(arm), 2),
                "mean_parts": round(sum(row["n_parts"] for row in arm) / len(arm), 2),
                "certified": sum(row["certified"] for row in arm),
            })
    return summary