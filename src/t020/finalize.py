"""CPU-only reproducible summaries/audit/artifact manifest. Never generates model outputs."""
import argparse
from src.t020.common import *

def main(action):
 if action=='analyze':
  import src.t020.analyze as a
  a.main();a.OUT=OUT/'repaired_v2';a.main()
  import src.t020.diagnostics as d
  d.OUT=OUT/'repaired_v2';d.main()
 elif action=='audit':
  import src.t020.audit as a
  a.OUT=OUT/'repaired_v2';a.main()
 else:
  records=[]
  for p in sorted(ART.rglob('*')):
   if p.is_file():records.append(dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
  write(OUT/'artifact_manifest.jsonl',records)
  write(OUT/'artifact_summary.json',dict(root=str(ART),files=len(records),bytes=sum(r['bytes'] for r in records),manifest_sha256=sha(OUT/'artifact_manifest.jsonl')))
  print(read(OUT/'artifact_summary.json'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('action',choices=['analyze','audit','manifest']);main(p.parse_args().action)
