"""Restore exact PNG inputs from bound source PDFs; zero model/network calls."""
import argparse
import base64
import copy
import hashlib
from pathlib import Path
import tempfile

from src.t018.study import ROOT,OUT,read,write,sha
from modules.step03_target_page_qa import convert_pdf_pages_to_base64_images


def main(restore=False,roundtrip=False):
    requests=read(OUT/'ablation/frozen_payloads.jsonl')
    cohorts={factor:{r['sample_id']:r for r in read(OUT/f'ablation/{factor}_cohort.jsonl')} for factor in ['P1','P2']}
    assets={}
    for req in requests:
        row=cohorts[req['factor']][req['sample_id']]
        pdf=ROOT/'data/MMLongBench/documents'/row['input']['doc_id']
        assert sha(pdf)==row['pdf_sha256']
        for asset in req['assets']:
            assets[asset['sha256']]=(asset,pdf)
    actual=[]
    if (OUT/'generation_requests.jsonl').exists():
        actual=[r for r in read(OUT/'generation_requests.jsonl') if r['event']=='request_start']
        for req in actual:
            if req['label'].startswith('capacity'):
                row=next(r for r in read(OUT/'ablation/P1_cohort.jsonl') if r['pdf_pages']>=13)
            else:
                name,sid,arm=req['label'].split(':');row=cohorts[name.replace('_rep','')][sid]
            pdf=ROOT/'data/MMLongBench/documents'/row['input']['doc_id']
            assert sha(pdf)==row['pdf_sha256']
            for asset in req['assets']:assets[asset['sha256']]=(asset,pdf)
    restored=0
    for digest,(asset,pdf) in assets.items():
        p=Path(asset['path'])
        if not p.exists():
            assert restore,'Missing PNG input; use --restore'
            imgs,_=convert_pdf_pages_to_base64_images(str(pdf),[asset['page']],150,False)
            blob=base64.b64decode(imgs[0]);assert hashlib.sha256(blob).hexdigest()==digest
            p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(blob);restored+=1
        assert sha(p)==digest
    checked=[]
    if roundtrip:
        for digest,(asset,pdf) in sorted(assets.items())[:10]:
            imgs,_=convert_pdf_pages_to_base64_images(str(pdf),[asset['page']],150,False)
            blob=base64.b64decode(imgs[0]);assert hashlib.sha256(blob).hexdigest()==digest
            with tempfile.TemporaryDirectory(prefix='t018-png-restore-') as temp:
                target=Path(temp)/'page.png';target.write_bytes(blob)
                assert target.read_bytes()==Path(asset['path']).read_bytes()
            checked.append(digest)
    # Reconstruct the actual model kwargs, including exact data URLs, and check
    # their canonical hashes against preflight; never call any client.
    for req in requests+actual:
        payload=copy.deepcopy(req['payload'])
        for msg in payload['messages']:
            if not isinstance(msg['content'],list):continue
            for part in msg['content']:
                if part.get('type')=='image_url':
                    digest=part['image_url']['url'].removeprefix('sha256:')
                    blob=Path(assets[digest][0]['path']).read_bytes()
                    part['image_url']['url']='data:image/png;base64,'+base64.b64encode(blob).decode()
        import json
        assert hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode()).hexdigest()==req['payload_sha256']
    write(OUT/'ablation/asset_recovery.json',dict(passed=True,unique_png_checked=len(assets),restored=restored,
        payloads_reconstructed=len(requests),roundtrip_digests=checked,model_requests=0,network_requests=0,
        actual_generation_payloads_reconstructed=len(actual),
        source_note='Exact 150dpi original renderer and PDF hashes; bitmap cache outside git, fully restorable.'))
    print(read(OUT/'ablation/asset_recovery.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--restore',action='store_true');p.add_argument('--roundtrip',action='store_true');a=p.parse_args();main(a.restore,a.roundtrip)
