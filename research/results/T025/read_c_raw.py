"""Read immutable packet raw streams; collapse only byte-identical repeated paragraphs."""
import argparse,json
from collections import Counter
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('sids',nargs='+');p.add_argument('--method',choices=['sd','sdp']);a=p.parse_args()
for s in a.sids:
 sid=s if s.startswith('mmlb-') else 'mmlb-'+s
 d=json.loads(Path('/home/yzx/doct/artifacts/T025/packets',sid+'.json').read_text());print('\nCASE',sid,d['case']['input'])
 for m in ([a.method] if a.method else ['sd','sdp']):
  q=d['methods'][m];r=q['result_v2'];print(m,'QA',r['pages_for_qa'],'TERMINAL',r['final_extraction'],'CANDIDATES',r['candidates'][0]['candidates'])
  for e in q['trace']['trace']:
   if e['event'] not in ['retrieval_raw','qa_raw']:continue
   x=e['raw_content'];blocks=x.split('\n\n');c=Counter(blocks);seen=set();print(e['event'],'chars',len(x),'paragraphs',len(blocks),'unique',len(c))
   for b in blocks:
    if b in seen:continue
    seen.add(b);print(('IDENTICAL_PARAGRAPH_OCCURRENCES='+str(c[b])+'\n') if c[b]>1 else '',b)
