"""Keep independent wire decoding current while T029 generation runs.

Only CPU evidence decoding is invoked. A failed cycle stops for inspection.
The terminal audit, rather than this watcher, performs the final full rehash.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from src.t029.runtime import save

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'research/results/T029'
DECODER = ROOT / 'src/t029/wire_audit_cache.py'
DECODER_SHA256 = '71ab0e9021cd37559e811b7ef3ea01eb478b22ff34630a256a4012ce76478bbb'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    args = parser.parse_args()
    if not args.run:
        print(json.dumps(dict(API_calls=False,run_enabled=False))); return
    with (OUT / '.cache_watch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        state = dict(pid=os.getpid(),started_unix=time.time(),no_API_calls=True,
                     decoder_sha256=DECODER_SHA256,source_path=str(Path(__file__).resolve()))
        try:
            while True:
                if hashlib.sha256(DECODER.read_bytes()).hexdigest() != DECODER_SHA256:
                    raise ValueError('Independent decoder source changed')
                if (OUT / 'generation_abort.json').exists():
                    raise RuntimeError('Generation aborted; final evidence requires inspection')
                complete = (OUT / 'generation_complete.json').exists()
                cmd = [sys.executable,'-m','src.t029.wire_audit_cache','--workers','2']
                if not complete: cmd += ['--max-new','256']
                state.update(stage='decoding',command=cmd,updated_unix=time.time())
                save(OUT / 'cache_watch_state.json',state)
                with (OUT / 'logs/cache_decode.log').open('ab',buffering=0) as output:
                    result = subprocess.run(cmd,cwd=ROOT,stdin=subprocess.DEVNULL,
                                            stdout=output,stderr=subprocess.STDOUT)
                if result.returncode:
                    raise RuntimeError(f'CPU decoder exited {result.returncode}; no automatic restart')
                progress = json.loads((OUT / 'wire_audit_cache_progress.json').read_text())
                state.update(stage='complete' if complete else 'waiting',updated_unix=time.time(),
                             cached_requests=progress['cached_requests'],
                             completed_physical=progress['completed_physical'])
                if complete and (progress['in_flight'] or progress['unknown_outcomes']
                                 or progress['cached_requests'] != progress['completed_physical']):
                    raise ValueError('Completed generation has unsettled or unaudited requests')
                save(OUT / 'cache_watch_state.json',state)
                print(json.dumps(state),flush=True)
                if complete: return
                time.sleep(60)
        except BaseException as exc:
            state.update(stage='stopped_requires_inspection',updated_unix=time.time(),
                         error_type=type(exc).__name__,error=str(exc))
            save(OUT / 'cache_watch_state.json',state)
            raise


if __name__ == '__main__':
    main()
