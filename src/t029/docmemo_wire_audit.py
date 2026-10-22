"""Hash every original DocMemo HTTP artifact without changing old assets."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from datetime import datetime,timezone
import gzip,hashlib,json,time
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'research/results/T029'
def main():
 t0=time.monotonic();ledger=ROOT/'research/results/T021/formal/docmemo/requests.jsonl';rows=[json.loads(x) for x in ledger.read_text().splitlines() if x.strip()];specs={}
 for row in rows:
  for kind in ['request','response']:
   path=row.get(kind+'_path');expected=row.get(kind+'_sha256')
   if path and expected:
    if path in specs:assert specs[path]==expected
    specs[path]=expected
 def check(spec):
  p,h=spec;b=Path(p).read_bytes();raw=gzip.decompress(b);assert hashlib.sha256(raw).hexdigest()==h,p
  return len(b),len(raw)
 with ThreadPoolExecutor(max_workers=4) as pool:checks=list(pool.map(check,specs.items()))
 res=json.loads((OUT/'docmemo_resources.json').read_text());cases=list(res['cases'].values());value=dict(passed=True,version='T029_DocMemo_all_HTTP_hash_audit_v1',created_utc=datetime.now(timezone.utc).isoformat(),all_physical_artifact_hashes=len(checks),compressed_bytes=sum(x[0] for x in checks),uncompressed_bytes=sum(x[1] for x in checks),cases=1091,physical_requests=sum(x['physical_requests'] for x in cases),physical_response_artifacts=sum(x['physical_response_files'] for x in cases),physical_QA_attempts=sum(x['qa_calls'] for x in cases),QA_attempt_distribution=dict(Counter(x['qa_calls'] for x in cases)),inventory_sha256=hashlib.sha256((OUT/'docmemo_resources.json').read_bytes()).hexdigest(),ledger_sha256=hashlib.sha256(ledger.read_bytes()).hexdigest(),seconds=time.monotonic()-t0,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),GPU_used=False,new_API_calls=0,source_policy='All1091 retained;12 error-only traces use old valid nav/QA request wire and CPU score recovery. HTTP failures have no fabricated response artifact.')
 (OUT/'docmemo_all_wire_audit.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');print(json.dumps(value,ensure_ascii=False))
if __name__=='__main__':main()
