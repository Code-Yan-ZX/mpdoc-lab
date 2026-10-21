from src.t019.common import ROOT,MODEL,PY,LOCK,read,write,append,canonical,digest,sha
from pathlib import Path
OUT=ROOT/'research/results/T020'
ART=Path('/home/yzx/doct/artifacts/T020')
def count(kind):
 p=OUT/f'{kind}_requests.jsonl'
 return sum(r['event']=='request_start' for r in read(p)) if p.exists() else 0
