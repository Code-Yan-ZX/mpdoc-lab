"""Build synthetic line-item grounding examples from financial statements.

Task: given a question naming a line item and a shuffled candidate list from the same
statement, return the candidate index. Split by company (train vs held-out).
"""
import json,random,re,sys
from pathlib import Path
sys.path.insert(0,'.')
from src.t104.fin_statements import TEXT, locate, block_numbers, year_order

ROOT=Path('research/results/T104')
COMPANIES={
 'NIKE_2021_10K.pdf':2021,'NETFLIX_2015_10K.pdf':2015,'ACTIVISIONBLIZZARD_2019_10K.pdf':2019,
 'AMAZON_2017_10K.pdf':2017,'COSTCO_2021_10K.pdf':2021,
 'BESTBUY_2023_10K.pdf':2023,'ADOBE_2015_10K.pdf':2015,'3M_2018_10K.pdf':2018,
}
TITLES=[('income','CONSOLIDATED STATEMENTS OF INCOME'),('income','CONSOLIDATED STATEMENTS OF OPERATIONS'),
        ('income','Consolidated Statements of Earnings'),('balance','CONSOLIDATED BALANCE SHEETS'),
        ('balance','Consolidated Balance Sheets'),('cashflow','CONSOLIDATED STATEMENTS OF CASH FLOWS')]
PARA={'cost of sales':['cost of goods sold','COGS'],'revenues':['revenue','total revenue','sales'],
      'net sales':['revenue','sales'],'total net revenues':['revenue','net revenue'],
      'net income':['net earnings','profit'],'inventories':['inventory'],
      'accounts payable':['payables'],'accounts receivable, net':['receivables'],
      'cash and equivalents':['cash'],'cash and cash equivalents':['cash'],
      'operating income':['operating profit'],'total assets':['assets'],
      'total current liabilities':['current liabilities'],'total current assets':['current assets'],
      'marketing':['advertising expense'],'research and development':['R&D']}
STOP=set("the a an of in on for to and or is are was were what which how many much total".split())
def toks(s): return {w for w in re.findall(r"[a-z0-9]+",s.lower()) if len(w)>2 and w not in STOP}
def main():
    rng=random.Random(20261219); rows=[]
    for doc,year in COMPANIES.items():
        items=set()
        for stmt,title in TITLES:
            page=locate(doc,title,year)
            if not page: continue
            lines=[re.sub(r'\s+',' ',l).strip() for l in TEXT[doc][page].splitlines()]
            for i,l in enumerate(lines):
                if not (3<=len(l)<=80): continue
                if sum(c.isalpha() for c in l) < 3: continue
                if re.fullmatch(r"[\(\)\$\d,.\s%-]+", l): continue
                low=l.lower()
                if any(k in low for k in ['in millions','in thousands','except per share','amounts in','fiscal year','table of contents','continued']): continue
                if len(toks(l))==0: continue
                nums,_=block_numbers(doc,page,l)
                idx=year_order(doc,page,year)
                if len(nums)>idx and nums[idx] is not None:
                    items.add(l)
        items=sorted(items)
        if len(items)<8: continue
        split='train' if doc in ('NIKE_2021_10K.pdf','NETFLIX_2015_10K.pdf','ACTIVISIONBLIZZARD_2019_10K.pdf','AMAZON_2017_10K.pdf','COSTCO_2021_10K.pdf') else 'test'
        for target in items:
            cands=rng.sample(items,min(12,len(items)))
            if target not in cands: cands[0]=target
            rng.shuffle(cands)
            variants=[target]+PARA.get(target.lower(),[])[:2]
            for v in variants:
                q=f"What is the value of {v} for fiscal year {year}?"
                rows.append({'split':split,'doc_id':doc,'year':year,'question':q,
                             'candidates':cands,'target':cands.index(target),'label':target})
    for sp in ['train','test']:
        sub=[r for r in rows if r['split']==sp]
        Path(ROOT/f'learn_ground_{sp}.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in sub)+'\n')
        print(sp,len(sub),'docs',len({r['doc_id'] for r in sub}))
    r=rows[0]; print(json.dumps(r,ensure_ascii=False)[:500])
if __name__=='__main__': main()
