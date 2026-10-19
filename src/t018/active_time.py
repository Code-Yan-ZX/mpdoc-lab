"""Carry the original active budget across a user-requested continuation."""
import json
import time
from pathlib import Path

OUT=Path(__file__).resolve().parents[2]/'research/results/T018'


def active_seconds():
    path=OUT/'active_time.json'
    if not path.exists():
        return time.time()-1792337052
    ledger=json.loads(path.read_text())
    return ledger['previous_active_seconds']+sum(
        (segment.get('ended_unix') or time.time())-segment['started_unix']
        for segment in ledger['continuation_segments'])+ledger.get('publication_allowance_seconds',0)


def enforce():
    if active_seconds()>=43200:
        raise RuntimeError('Original T018 cumulative active-time limit exhausted')
