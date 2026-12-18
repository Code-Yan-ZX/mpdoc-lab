"""Exact-match scoring for T104 count/enumerate/list answers."""
import ast
import json
import re


def norm_str(x):
    x = str(x).strip().lower()
    x = re.sub(r"[\s]+", " ", x)
    x = x.strip(" .,;:'\"")
    return x


def parse_int(x):
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x
    if isinstance(x, float):
        return int(round(x))
    m = re.search(r"-?\d+(?:\.\d+)?", str(x))
    if not m:
        return None
    v = float(m.group(0))
    return int(round(v)) if abs(v - round(v)) < 1e-6 else v


def parse_list(x):
    if isinstance(x, list):
        return [norm_str(i) for i in x]
    if isinstance(x, str):
        try:
            v = ast.literal_eval(x)
            if isinstance(v, (list, tuple)):
                return [norm_str(i) for i in v]
        except Exception:
            pass
        return [norm_str(i) for i in re.split(r"[,;\n]", x) if i.strip()]
    return []


def score(fmt, pred, gold):
    if fmt == "Int":
        p, g = parse_int(pred), parse_int(gold)
        return None if p is None else float(p == g)
    if fmt == "Float":
        try:
            p, g = float(parse_int(pred)), float(parse_int(gold))
            return float(abs(p - g) <= max(1e-6, 0.01 * abs(g)))
        except Exception:
            return 0.0
    if fmt == "List":
        p = sorted(parse_list(pred))
        g = sorted(parse_list(gold))
        return float(p == g)
    return float(norm_str(pred) == norm_str(gold))
