"""Final IL4/control4 comparisons; refuses an incomplete four-seed training set."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):
    os.environ[key]='1'
import json
from pathlib import Path
import sys
import numpy as np
ROOT=Path('/workspace/cx');OUT=ROOT/'handoff/nov09/results'
sys.path[:0]=[str(ROOT/'handoff/nov09_pipeline'),str(ROOT/'handoff/nov09_eval')]
from evaluate_precision import moments,metrics,mean_pred,bootstrap_delta
from cache_guard_proposal import expected_provenance,validate_cache
seeds=(300,400,500,600)
for seed in seeds:
    status=json.loads((OUT/f'N9IL_s{seed}.status.json').read_text())
    assert status['state']=='complete' and status.get('exit_code')==0,(seed,status['state'])
y=np.load(OUT/'valid_scored_y.npy',mmap_mode='r')
layout=dict(np.load(OUT/'valid_scored_layout.npz'));offsets=layout['offsets']
frozen={}
for family in ('N9IL','LE8T'):
    for variant in ('own','export'):
        for seed in seeds:
            name=f'{family}_s{seed}'
            expected=expected_provenance(ROOT,name,variant,4,1000,offsets)
            frozen[(name,variant)]=validate_cache(OUT/f'{name}.{variant}.scored.npy',expected)
print('CACHE_PROVENANCE_FROZEN: remaining comparison uses only completed prediction arrays',flush=True)
def ensemble(family,variant):
    return mean_pred([frozen[(f'{family}_s{seed}',variant)] for seed in seeds])
report={'notes':['All four fixed seeds use canonical bs4/chunk1000/FASTSCAN1 caches with checked provenance.',
    'Own compares bf16 against bf16; export compares fp32 against fp32.',
    'Bootstrap uses 1000 whole-sequence paired draws and excludes training-seed uncertainty.'],
    'comparisons':{}}
scores={}
for variant in ('own','export'):
    a=moments(y,ensemble('N9IL',variant),offsets)
    b=moments(y,ensemble('LE8T',variant),offsets)
    aa=metrics(a,layout);bb=metrics(b,layout);scores[variant]=aa
    result={'candidate':aa,'control':bb,'delta_by_slice':{k:aa[k]-bb[k] for k in aa}}
    for tag,subset in [('all_valid',None),('V2',layout['v2']),('V2_clean737',layout['v2_clean'])]:
        result[tag]=bootstrap_delta(a,b,reps=1000,subset=subset)
    report['comparisons'][variant]=result
    print(variant,json.dumps(result),flush=True)
report['IL4_export_minus_own']={k:scores['export'][k]-scores['own'][k] for k in scores['own']}
f=OUT/'interleave_homogeneous_comparison.json'
f.write_text(json.dumps(report,indent=2)+'\n');print('REPORT',f,flush=True)
