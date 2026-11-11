#!/usr/bin/env python3
"""T059 inspect and run entry point; run requires a separately frozen plan."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.t059.source import load_case
from src.t059.study import inspect_case, run

parser=argparse.ArgumentParser()
sub=parser.add_subparsers(dest='command',required=True)
p=sub.add_parser('inspect'); p.add_argument('--sample-id',required=True)
p=sub.add_parser('run'); p.add_argument('--plan',required=True); p.add_argument('--split',required=True,choices=['interface','formal']); p.add_argument('--out',required=True); p.add_argument('--art',required=True)
a=parser.parse_args()
if a.command=='inspect': print(json.dumps(inspect_case(load_case(a.sample_id)),ensure_ascii=False,indent=2))
else: run(a.plan,a.split,a.out,a.art)
