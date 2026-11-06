"""Explicit same-configuration service for the user-authorized T053 restart."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.t053.runtime import ServiceConfig, serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--gpu', required=True, type=int)
    parser.add_argument('--deadline-unix', required=True, type=float)
    args = parser.parse_args()
    if not args.execute:
        parser.error('Requires --execute; --help never starts a service')
    serve(ServiceConfig(gpu=args.gpu, deadline_unix=args.deadline_unix),
          art='/home/yzx/doct/artifacts/T053/resume_20261106',
          out=ROOT/'research/results/T053/resume_20261106')


if __name__ == '__main__':
    main()
