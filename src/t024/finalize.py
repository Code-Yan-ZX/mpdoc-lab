"""Bind completed frontend evidence before the first downstream LLM request."""
import json
from pathlib import Path

from src.t024.prepare import OUT, ROOT, plan, rows, save, sha

def main():
    # Completion is checked before creating the immutable generation plan.
    inputs=rows(OUT/'input.jsonl');frontend=rows(OUT/'candidate_provenance.jsonl')
    assert [r['sample_id'] for r in frontend]==[r['sample_id'] for r in inputs]
    events=rows(OUT/'online_requests.jsonl')
    starts=[r['sample_id'] for r in events if r['event']=='start']
    ends=[r['sample_id'] for r in events if r['event']=='end' and r['status']=='complete']
    assert len(starts)==len(set(starts))==80 and set(starts)==set(ends)
    assert all(r['llm_requests']==0 and r['network_attempts']==0 for r in frontend)
    plan()
    frozen=json.loads((OUT/'freeze.json').read_text())
    resources=frozen['resources']
    for name in ['online_requests.jsonl','online_sessions.jsonl','online_source_manifest.json',
                 'retrieval_freeze_v2.json','preflight_archive.json']:
        path=OUT/name;resources[str(path)]=sha(path)
    actual_source=json.loads((OUT/'online_source_manifest.json').read_text())
    frozen['retrieval_freeze_sha256']=actual_source['retrieval_freeze_sha256']
    correction=ROOT/'research/protocols/T024_environment_correction.md'
    frozen['sources'][str(correction)]=sha(correction)
    frozen['frontend_environment_correction']={
        'formal_freeze':actual_source['retrieval_freeze_path'],
        'discarded_preflight':'research/results/T024/preflight_archive.json'}
    for item in json.loads((OUT/'baseline_snapshot.json').read_text()):
        path=ROOT/item['path'];assert sha(path)==item['sha256']
        resources[str(path)]=item['sha256']
    save(OUT/'resource_manifest.json',resources)
    save(OUT/'freeze.json',frozen)
    print(json.dumps({'generation_freeze_sha256':sha(OUT/'freeze.json'),
                      'protected_old_assets':len(json.loads((OUT/'baseline_snapshot.json').read_text())),
                      'frozen_resources':len(resources)}))

if __name__=='__main__':main()
