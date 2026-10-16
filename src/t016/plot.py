"""Render saved descriptive budget curves; no model calls.

Run with the existing mineru Python environment, which has matplotlib.
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
directory=ROOT/'research/results/T016'
with (directory/'budget_curve.csv').open() as handle:
    rows=list(csv.DictReader(handle))
fig,axes=plt.subplots(1,3,figsize=(12.5,3.7),sharey=True)
colors={'fixed':'#64748b','operator':'#2563eb','generic':'#ea580c'}
for field,axis,label in zip(('mean_qa_calls','mean_qa_tokens','mean_policy_tokens'),axes,
        ('QA calls','Cumulative QA tokens (thousands)','QA + controller tokens (thousands)')):
    for policy,color in colors.items():
        selected=sorted([r for r in rows if r['arm'].startswith(policy+'_')],key=lambda r:int(r['round']))
        x=[float(r[field])/(1000 if 'tokens' in field else 1) for r in selected]
        y=[float(r['accuracy_pct']) for r in selected]
        axis.plot(x,y,'o-',color=color,label=policy)
        for a,b,r in zip(x,y,selected):
            axis.annotate(r['round'],(a,b),xytext=(3,6),textcoords='offset points',fontsize=8,color=color)
    axis.set_xlabel(label)
    axis.grid(alpha=.2)
    axis.set_ylim(48,65)
axes[0].set_ylabel('Accuracy (%) on same 80 questions')
axes[-1].legend(frameon=False,fontsize=9)
fig.suptitle('Saved T015 prefixes: 1 / 2 / 3 QA rounds, no consolidation',fontsize=12)
fig.text(.5,.015,'Exploratory point estimates; matched collection, nominal prefix costs; no measured online speedup.',
         ha='center',fontsize=9,color='#475569')
fig.tight_layout(rect=(0,.05,1,.94))
fig.savefig(directory/'budget_curve.svg')
fig.savefig(directory/'budget_curve.png',dpi=170)
svg=directory/'budget_curve.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
