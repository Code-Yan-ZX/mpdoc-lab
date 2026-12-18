"""T062-owned finite Qwen service, delegated to the existing service owner."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .common import ART, MODEL, OUT, PLAN, PYTHON, load_plan


def adapted_load(path=PLAN):
    plan, ph = load_plan(path)
    cfg = plan['services']['reader']
    expected = dict(gpu=2, port=8062, model_alias='docmemo-model', model_path=MODEL,
                    python=PYTHON, max_model_len=32768, memory=.60,
                    max_num_seqs=8, max_num_batched_tokens=4096, max_images=8)
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError('Unexpected T062 service configuration')
    if not Path(cfg['flashinfer_workspace_base']).resolve().is_relative_to(ART.resolve()):
        raise ValueError('Compiler workspace must belong to T062')
    return plan, ph, Path(path).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=['check', 'serve'])
    p.add_argument('--plan', default=str(PLAN))
    p.add_argument('--execute', action='store_true')
    args = p.parse_args()
    from src.t057 import service
    plan, ph, _ = adapted_load(args.plan)
    if args.action == 'check':
        print(json.dumps({'plan_sha256': ph, 'service_command': service.command(plan['services']['reader'])}))
        return
    if not args.execute:
        raise SystemExit('serve requires --execute')
    service.ART, service.OUT, service.load_plan = ART, OUT, adapted_load
    service.serve('reader', args.plan)


if __name__ == '__main__':
    main()
