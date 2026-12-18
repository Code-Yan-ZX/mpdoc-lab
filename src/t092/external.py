"""Apply the T092 repair to the small T090 external cohorts."""

import argparse
from pathlib import Path

from src.t091 import common, external
from src.t092 import study


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("research/results/T092/external"))
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name, loader in (("budget", external.load_budget), ("missing", external.load_missing)):
        docs = loader()
        for variant, config in (("exact", {}), ("tokens", {"tokens": True})):
            rows = [study.repair(doc, config) for doc in docs]
            common.write_rows(args.out / f"{name}_{variant}_repairs.jsonl", rows)
            common.write_json(args.out / f"{name}_{variant}_summary.json", study.summarize(rows))
            summary = study.summarize(rows)
            print(name, variant, summary["base_strict"], summary["repaired_strict"],
                  summary["wins"], summary["losses"], summary["triggered"])


if __name__ == "__main__":
    main()