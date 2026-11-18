"""Summarize the frozen Test results only; never runs a model or fits a rule."""
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/mycarrier-phase10-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root=Path(__file__).resolve().parent
source=root/'results-v1'
out=root/'summary-v1'
out.mkdir(exist_ok=False)
metrics=list(csv.DictReader((source/'metrics.csv').open()))
primary=[r for r in metrics if r['comparison_role']=='primary_matched']
assert len(primary)==4
assert all(int(r['known_query_count'])==102 and int(r['unknown_query_count'])==59 for r in primary)
with (out/'primary-comparison.csv').open('x',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(primary[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(primary)
paired=json.loads((source/'paired_comparisons.json').read_text())
with (out/'paired-deltas.csv').open('x',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(paired[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(paired)
unknown=json.loads((source/'unknown_analysis.json').read_text())
by_id=[]
for row in unknown:
    if row['gallery_protocol']=='locked_single':continue
    by_id.extend({'gallery_protocol':row['gallery_protocol'],
                  'validation_fpir_target':row['validation_fpir_target'],**item}
                 for item in row['per_proxy_id'])
with (out/'unknown-by-id.csv').open('x',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=list(by_id[0]),lineterminator='\n')
    writer.writeheader();writer.writerows(by_id)

fig,axes=plt.subplots(1,2,figsize=(8.2,3.8),layout='constrained')
for mode,label,color,offset in [('reduced_single','1 image','#456990',-.17),
                               ('reduced_mean2','2 images, mean','#028678',.17)]:
    rows=sorted([r for r in primary if r['gallery_protocol']==mode],key=lambda r:float(r['validation_fpir_target']))
    for ax,metric,title in zip(axes,['fnir','fpir'],['Known FNIR','Unknown FPIR']):
        values=[100*float(r[metric]) for r in rows]
        bars=ax.bar([offset,1+offset],values,width=.32,color=color,label=label)
        ax.bar_label(bars,labels=[f'{value:.2f}%' for value in values],padding=3,fontsize=9)
        ax.set_title(title);ax.set_xticks([0,1],['Validation target 5%','Validation target 10%'],fontsize=8)
        ax.set_ylabel('Observed Test rate (%)');ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
axes[0].set_ylim(0,65);axes[1].set_ylim(0,12)
axes[1].legend(fontsize=8,loc='upper right')
fig.suptitle('Fixed Last2 seed42 epoch3 — same Known102 / Unknown59')
fig.savefig(out/'fixed-threshold-comparison.svg')
fig.savefig(out/'fixed-threshold-comparison.png',dpi=160)
plt.close(fig)
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
receipt={'schema':'phase10-posthoc-summary-v1','script_sha256':sha(Path(__file__)),
         'source_files_sha256':{p.name:sha(p) for p in source.iterdir() if p.is_file()},
         'outputs_sha256':{p.name:sha(p) for p in out.iterdir() if p.is_file()},
         'model_inference_calls':0,'threshold_tuning_calls':0,'matplotlib_version':matplotlib.__version__}
with (out/'summary-verification.json').open('x') as f:
    json.dump(receipt,f,indent=2);f.write('\n')
