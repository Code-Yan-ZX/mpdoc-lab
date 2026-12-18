import json, os
from pathlib import Path
import fitz
DOC=Path('/home/yzx/doct/artifacts/data/MMLongBench/documents')
OUT=Path('/home/yzx/doct/artifacts/pagecache/dpi150')
docs=sorted({x['doc_id'] for x in json.load(open('data/MMLongBench/samples.json'))})
made=0
for d in docs:
    stem=d[:-4]; out=OUT/stem; out.mkdir(parents=True,exist_ok=True)
    pdf=fitz.open(DOC/d)
    for i,page in enumerate(pdf,start=1):
        p=out/f'page_{i:04d}.png'
        if p.exists(): continue
        pix=page.get_pixmap(dpi=150)
        pix.save(p); made+=1
    pdf.close()
print('rendered',made)
