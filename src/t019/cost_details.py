"""Offline group-level physical call cost and complete external artifact inventory."""
from collections import defaultdict
import json
import numpy as np
from src.t019.common import *

def main():
    groups=defaultdict(list)
    for kind in ['generation','judge']:
        ev=read(OUT/f'{kind}_requests.jsonl');starts={r['request_id']:r for r in ev if r['event']=='request_start'}
        for end in ev:
            if end['event']!='request_end':continue
            s=starts[end['request_id']];parts=s['label'].split(':')
            group=kind+':'+((parts[0]+':'+parts[2]) if parts[0] in ['formal','original','corrected'] else parts[0])
            groups[group].append(end)
    summary={}
    for group,rows in sorted(groups.items()):
        usage=[r.get('response',{}).get('usage',{}) or {} for r in rows if r.get('success')]
        lat=[r['seconds'] for r in rows]
        summary[group]=dict(actual_http_requests=len(rows),failed_requests=sum(not r.get('success') for r in rows),prompt_tokens=sum(u.get('prompt_tokens',0) for u in usage),completion_tokens=sum(u.get('completion_tokens',0) for u in usage),latency_sum_seconds=sum(lat),latency_mean_seconds=float(np.mean(lat)),latency_p50_seconds=float(np.median(lat)),latency_p95_seconds=float(np.percentile(lat,95)),currency_cost=None)
    write(OUT/'cost_details.json',dict(groups=summary,currency_cost_status='Unknown local GPU tariff and relay invoice/rate. Token quantities and actual attempts are observed; no monetary estimate invented.',latency_note='Per-request includes decoding/prefill/queue and prefix cache effects; sums overlap under concurrency. Do not interpret summed latency as GPU occupancy.'))
    manifest=[dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(ART.rglob('*')) if p.is_file()]
    write(OUT/'artifact_manifest.jsonl',manifest)
    write(OUT/'artifact_summary.json',dict(root=str(ART),files=len(manifest),bytes=sum(r['bytes'] for r in manifest),manifest_sha256=sha(OUT/'artifact_manifest.jsonl'),contains=['exact canonical wire request body gzip (including base64; auth excluded)','original PDF page PNGs','complete tokenize token arrays'],reconstruct='io.decode_payload + common.canonical; verify recorded wire SHA256'))
    print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()
