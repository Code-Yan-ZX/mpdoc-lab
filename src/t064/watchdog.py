"""Independent expiry for a recorded T064 GPU session, including controller loss."""
from __future__ import annotations

import argparse
import time

from .common import OUT, save
from src.t063.workflow import owned_session, process_alive, stop_owned


def guard(pid, ticks, parent, parent_ticks, deadline, owner_id, ph):
    reason = 'owner_exited'
    while owned_session(pid, ticks):
        if not process_alive(parent, parent_ticks):
            reason = 'controller_disappeared'
            break
        if time.time() >= deadline:
            reason = 'frozen_owner_deadline'
            break
        time.sleep(2)
    remaining = stop_owned(pid, ticks)
    save(OUT / 'watchdog_receipts' / (owner_id+'.json'), dict(plan_sha256=ph,
        owner_id=owner_id, owner_pid=pid, start_ticks=ticks, reason=reason,
        unix=time.time(), released=not remaining, remaining_owned_processes=sorted(remaining)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('pid', 'ticks', 'parent', 'parent-ticks'):
        parser.add_argument('--'+name, type=int, required=True)
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--owner-id', required=True)
    parser.add_argument('--plan-sha', required=True)
    args = parser.parse_args()
    if not args.owner_id.replace('_', '').replace('-', '').isalnum():
        raise ValueError('Unsafe owner identity')
    guard(args.pid, args.ticks, args.parent, args.parent_ticks, args.deadline, args.owner_id, args.plan_sha)


if __name__ == '__main__':
    main()
