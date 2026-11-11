"""T060 ownership-checked serving through the existing finite service owner."""
import argparse
from pathlib import Path

from .common import ART, OUT, PLAN, load_plan


def adapted_load(path=PLAN):
    plan, ph = load_plan(path)
    return plan, ph, Path(path).parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['serve'])
    parser.add_argument('--plan',default=str(PLAN))
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args()
    if not args.execute:
        raise SystemExit('serve requires --execute')
    from src.t057 import service
    service.ART,service.OUT,service.load_plan=ART,OUT,adapted_load
    service.serve('reader', args.plan)


if __name__=='__main__':
    main()
