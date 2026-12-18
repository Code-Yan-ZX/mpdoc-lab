"""Fresh-split mechanism checks: role-order equivariance and header-text counterfactual."""

import argparse
import copy
import json
import re
from pathlib import Path

from src.t087 import binding
from src.t088 import reader
from src.t090 import followup
from src.t093 import evaluate

OUT = Path("research/results/T095")
COHORTS = (Path("research/results/T093_fresh"), Path("research/results/T094_val"))


def _norm(text):
    return re.sub(r"\s+", " ", text.strip().casefold())


def _ids(prediction):
    return [edge["candidate_id"] if edge else None for edge in prediction["edges"]]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUT)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cohort in COHORTS:
        for doc in evaluate.load_documents(cohort):
            case, reference = doc["case"], doc["reference"]
            views = doc["full_views"]
            base = followup.nearest_before_row(case, views)
            record = {"id": doc["id"], "cohort": cohort.name, "stratum": doc["stratum"],
                      "roles": case["roles"], "base_ids": _ids(base),
                      "base_strict": reader._strict_result(base, case, reference)["strict_pair"]}
            reversed_roles = case["roles"][::-1]
            role_swap = binding.select(case, header_views=views, roles=reversed_roles)
            record["role_order_equivariant"] = _ids(role_swap) == _ids(base)[::-1]
            swapped = copy.deepcopy(views)
            found = False
            for view in swapped:
                for row in view.get("rows") or []:
                    for cell in row.get("cells", []):
                        text = _norm(cell["text"])
                        if text == _norm(case["roles"][0]):
                            cell["text"] = case["roles"][1]
                            found = True
                        elif text == _norm(case["roles"][1]):
                            cell["text"] = case["roles"][0]
                            found = True
            record["text_swap_available"] = found
            if found:
                counterfactual = followup.nearest_before_row(case, swapped)
                record["text_swap_ids"] = _ids(counterfactual)
                record["text_swap_equivariant"] = _ids(counterfactual) == _ids(base)[::-1]
            else:
                record["text_swap_ids"] = None
                record["text_swap_equivariant"] = None
            rows.append(record)
    common_summary = {
        "n": len(rows),
        "role_order_equivariant": sum(row["role_order_equivariant"] for row in rows),
        "text_swap_available": sum(row["text_swap_available"] for row in rows),
        "text_swap_equivariant": sum(bool(row["text_swap_equivariant"]) for row in rows),
        "base_strict": sum(row["base_strict"] for row in rows),
    }
    from src.t091 import common
    common.write_rows(args.out / "mechanism.jsonl", rows)
    common.write_json(args.out / "mechanism_summary.json", common_summary)
    print(json.dumps(common_summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()