"""Verify every unique current QA PNG against the claimed original PDF page."""
import hashlib
import fitz
from src.t019.common import *
def main():
    seen={};reports=[]
    for name in ['cohort','capacity_cohort']:
        for row in read(OUT/f'{name}.jsonl'):
            doc=row['input']['doc_id'];pdf=ROOT/'data/MMLongBench/documents'/doc
            for index,a in enumerate(row['assets']):
                assert a['page']==row['pages'][index]
                key=(doc,a['page'])
                if key not in seen:
                    assert sha(pdf)==row['pdf_sha256']
                    with fitz.open(pdf) as f:
                        page=f[a['page']-1];b=page.get_pixmap(dpi=150).tobytes('png')
                        dims=[page.rect.width,page.rect.height]
                    expected=hashlib.sha256(b).hexdigest();assert expected==a['sha256']==sha(a['path']),key
                    seen[key]=expected;reports.append(dict(doc_id=doc,page=a['page'],png_sha256=expected,pdf_sha256=row['pdf_sha256'],physical_page_one_based=True,dpi=150,pdf_page_size_points=dims))
            assert len(row['assets'])==len(row['pages'])
    write(OUT/'image_audit.json',dict(passed=True,unique_pages=len(seen),reports=reports))
    print(__import__('json').dumps(dict(passed=True,unique_pages=len(seen))),flush=True)
if __name__=='__main__':main()
