"""Compare completed FP4 and control4 with identical fp32 inference."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):
    os.environ[key]='1'
import argparse
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,'/workspace/cx/handoff/nov09_pipeline')
from evaluate_precision import moments,metrics,mean_pred,bootstrap_delta
ap=argparse.ArgumentParser()
ap.add_argument('--out',type=Path,default=Path('/workspace/cx/handoff/nov09/results'))
OUT=ap.parse_args().out
y=np.load(OUT/'valid_scored_y.npy',mmap_mode='r')
layout=dict(np.load(OUT/'valid_scored_layout.npz'));offsets=layout['offsets']
def ensemble(family):
    return mean_pred([np.load(OUT/f'{family}_s{s}.export.scored.npy',mmap_mode='r') for s in (300,400,500,600)])
p=ensemble('N9FP');mm=moments(y,p,offsets);met=metrics(mm,layout)
report={'notes':['All predictions use bs4/chunk1000/fp32/FASTSCAN1. Four fixed seeds per ensemble.',
    'Bootstrap resamples whole sequences; it does not include training-seed uncertainty.'],
    'candidate':met,'comparisons':{}}
for family in ('LE8T','N9MASK','N9UM'):
    ctrl=moments(y,ensemble(family),offsets);cm=metrics(ctrl,layout)
    entry={'control':cm,'delta_by_slice':{k:met[k]-cm[k] for k in met}}
    for tag,subset in [('all_valid',None),('V2',layout['v2']),('V2_clean737',layout['v2_clean'])]:
        entry[tag]=bootstrap_delta(mm,ctrl,reps=1000,subset=subset)
    report['comparisons'][family]=entry
    print(family,json.dumps(entry),flush=True)
f=OUT/'fp32_homogeneous_comparison.json';f.write_text(json.dumps(report,indent=2)+'\n')
print('REPORT',f,flush=True)
