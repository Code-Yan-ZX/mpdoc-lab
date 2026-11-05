"""Explicit T053 finite service owner; --help never launches anything."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.t053.runtime import ServiceConfig, serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--gpu', type=int, default=2)
    parser.add_argument('--port', type=int, default=8053)
    parser.add_argument('--memory', type=float, default=.47)
    parser.add_argument('--max-model-len', type=int, default=65536)
    parser.add_argument('--deadline-unix', type=float, required=True)
    parser.add_argument('--idle-seconds', type=int, default=2700)
    args = parser.parse_args()
    if not args.execute: parser.error('Requires --execute; no implicit service launch')
    serve(ServiceConfig(gpu=args.gpu, port=args.port, memory=args.memory, max_model_len=args.max_model_len,
                        deadline_unix=args.deadline_unix, idle_seconds=args.idle_seconds))


if __name__ == '__main__': main()
