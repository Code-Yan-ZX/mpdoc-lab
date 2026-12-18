"""Evidence-order policies and certificate-triggered stopping."""

import random

from src.t091 import common, identify


def rank_order(doc):
    """The T090 rank_probes order: target part, table match, page distance."""
    target = doc["case"]["target_part"]["id"]
    row_page = doc["case"]["row"]["page"]

    def key(part):
        meta = doc["meta"][part]
        return (part != target, not meta["table_match"], meta["page"] > row_page,
                abs(meta["page"] - row_page), meta["page"], part)

    return sorted(doc["parts"], key=key)


def upstream_order(doc):
    """Nearest preceding source first, then the target page, then later pages."""
    target = doc["case"]["target_part"]["id"]
    row_page = doc["case"]["row"]["page"]

    def key(part):
        meta = doc["meta"][part]
        return (part != target, not (meta["page"] < row_page), abs(meta["page"] - row_page),
                not meta["table_match"], part)

    return sorted(doc["parts"], key=key)


def local_order(doc):
    """Same-page readable header first, then nearest preceding source, then later pages."""
    target = doc["case"]["target_part"]["id"]
    row_page = doc["case"]["row"]["page"]

    def key(part):
        meta = doc["meta"][part]
        return (meta["kind"] != "local_header", meta["page"] >= row_page,
                abs(meta["page"] - row_page), part)

    return sorted(doc["parts"], key=key)


def uniform_order(doc):
    return sorted(doc["parts"], key=lambda part: (doc["meta"][part]["page"], part))


def random_order(doc, seed):
    order = list(doc["parts"])
    random.Random(seed).shuffle(order)
    return order


def _record(doc, parts, profile, result, stopped, order):
    return {
        "parts": list(parts),
        "n_parts": len(parts),
        "cost": common.cost(doc, parts),
        "strict": result["strict_pair"],
        "value_hits": all(result["value_source_hits"]),
        "heading_hits": all(result["heading_source_hits"]),
        "correspondence": profile["correspondence"],
        "answer": profile["answer"],
        "source": profile["source"],
        "margin": profile["margin"],
        "certified": identify.certificate(profile, 0.0) if parts else False,
        "stopped": stopped,
        "order": list(order),
    }


def fixed(doc, k):
    order = rank_order(doc)
    parts = order[:k]
    if not parts:
        return _record(doc, [], identify.levels(doc["case"], doc["reference"], [], text="fixed"), {
            "strict_pair": False, "value_source_hits": [False, False], "heading_source_hits": [False, False]
        }, True, order)
    prediction, result = common.score(doc, parts)
    profile = identify.levels(doc["case"], doc["reference"], common.views_for(doc, parts), text="fixed")
    return _record(doc, parts, profile, result, True, order)


def full(doc):
    parts = list(doc["parts"])
    prediction, result = common.score(doc, parts)
    profile = identify.levels(doc["case"], doc["reference"], common.views_for(doc, parts), text="full")
    return _record(doc, parts, profile, result, True, rank_order(doc))


def certificate_stop(doc, tau, order_kind="upstream"):
    if order_kind == "upstream":
        order = upstream_order(doc)
    elif order_kind == "local":
        order = local_order(doc)
    elif order_kind == "rank":
        order = rank_order(doc)
    elif order_kind == "uniform":
        order = uniform_order(doc)
    else:
        raise ValueError(f"Unknown order {order_kind}")
    chosen = []
    profile = identify.levels(doc["case"], doc["reference"], [], text="stop")
    result = {"strict_pair": False, "value_source_hits": [False, False], "heading_source_hits": [False, False]}
    for part in order:
        chosen.append(part)
        prediction, result = common.score(doc, chosen)
        profile = identify.levels(doc["case"], doc["reference"], common.views_for(doc, chosen), text="stop")
        if identify.certificate(profile, tau):
            return _record(doc, chosen, profile, result, True, order)
    return _record(doc, chosen, profile, result, False, order)


def certificate_stop_random(doc, tau, seed):
    order = random_order(doc, seed)
    chosen = []
    profile = identify.levels(doc["case"], doc["reference"], [], text="stop_random")
    result = {"strict_pair": False, "value_source_hits": [False, False], "heading_source_hits": [False, False]}
    for part in order:
        chosen.append(part)
        prediction, result = common.score(doc, chosen)
        profile = identify.levels(doc["case"], doc["reference"], common.views_for(doc, chosen), text="stop_random")
        if identify.certificate(profile, tau):
            return _record(doc, chosen, profile, result, True, order)
    return _record(doc, chosen, profile, result, False, order)


def oracle_order(doc, tau):
    witness = identify.minimal_witness(doc)
    if witness is None:
        return full(doc)
    first = [part for part in witness["parts"] if part in doc["parts"]]
    rest = [part for part in upstream_order(doc) if part not in first]
    order = first + rest
    chosen = []
    profile = identify.levels(doc["case"], doc["reference"], [], text="oracle_order")
    result = {"strict_pair": False, "value_source_hits": [False, False], "heading_source_hits": [False, False]}
    for part in order:
        chosen.append(part)
        prediction, result = common.score(doc, chosen)
        profile = identify.levels(doc["case"], doc["reference"], common.views_for(doc, chosen), text="oracle_order")
        if identify.certificate(profile, tau):
            return _record(doc, chosen, profile, result, True, order)
    return _record(doc, chosen, profile, result, False, order)


def oracle_subset(doc):
    witness = identify.minimal_witness(doc)
    if witness is None:
        return full(doc) | {"oracle": False}
    parts = witness["parts"]
    prediction, result = common.score(doc, parts)
    profile = identify.levels(doc["case"], doc["reference"], common.views_for(doc, parts), text="oracle_subset")
    return _record(doc, parts, profile, result, True, rank_order(doc)) | {"oracle": True}