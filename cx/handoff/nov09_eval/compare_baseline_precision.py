"""Read completed scored caches; compare MASK/control with identical arithmetic."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','TORCH_NT'):
    os.environ[key]='1'
import json
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,'/workspace/cx/handoff/nov09_pipeline')
from evaluate_precision import moments, metrics, mean_pred, bootstrap_delta

OUT=Path('/workspace/cx/handoff/nov09/results')
Y=np.load(OUT/'valid_scored_y.npy',mmap_mode='r')
layout=dict(np.load(OUT/'valid_scored_layout.npz'))
offsets=layout['offsets']


def load(name,variant):
    return np.load(OUT/f'{name}.{variant}.scored.npy',mmap_mode='r')


def compare(a,b):
    am=moments(Y,a,offsets);bm=moments(Y,b,offsets)
    aa=metrics(am,layout);bb=metrics(bm,layout)
    out={'candidate':aa,'control':bb,'delta_by_slice':{k:aa[k]-bb[k] for k in aa}}
    for k,subset in [('all_valid',None),('V2',layout['v2']),('V2_clean737',layout['v2_clean'])]:
        out[k]=bootstrap_delta(am,bm,reps=1000,subset=subset)
    return out


result={'notes':['Only existing checkpoints; no training or checkpoint mutation.',
    'own = bf16 inference, export = fp32 inference, both use bs4/chunk1000.',
    'Bootstrap resamples complete sequences and excludes training-seed uncertainty.',
    'No claim about an eight-model fp32 control: only four controls were evaluated.'],
    'own_vs_legacy_per_seed':{}}
base={}
for variant in ('own','export','legacy'):
    base[variant]=mean_pred([load(f'LE8T_s{s}',variant) for s in (300,400,500,600)])
for s in (300,400,500,600):
    a=load(f'LE8T_s{s}','own');b=load(f'LE8T_s{s}','legacy')
    am=metrics(moments(Y,a,offsets),layout);bm=metrics(moments(Y,b,offsets),layout)
    delta={k:am[k]-bm[k] for k in am}
    # Small bounded working arrays; every scored prediction enters error checks.
    se=0.;n=0;mx=0.;same=0
    for start in range(0,len(a),100000):
        aa=np.asarray(a[start:start+100000],np.float32)
        bb=np.asarray(b[start:start+100000],np.float32)
        dd=aa.astype(np.float64)-bb
        se+=np.square(dd).sum();n+=dd.size;mx=max(mx,float(abs(dd).max()))
        same+=np.count_nonzero(aa.astype(np.float16)==bb.astype(np.float16))
    result['own_vs_legacy_per_seed'][str(s)]={'delta_by_slice':delta,
        'rmse_prediction':float(np.sqrt(se/n)),'max_abs_prediction':mx,
        'equal_after_fp16_fraction':float(same/n),
        'global_score_within_1e_5':abs(delta['all_valid'])<=1e-5}
result['control4_own_vs_legacy']=compare(base['own'],base['legacy'])
result['control4_export_vs_own']=compare(base['export'],base['own'])
for variant in ('own','export'):
    mask=mean_pred([load(f'N9MASK_s{s}',variant) for s in (300,400,500,600)])
    result[f'MASK4_vs_control4_{variant}']=compare(mask,base[variant])
f=OUT/'baseline_precision_comparison.json'
f.write_text(json.dumps(result,indent=2)+'\n')
for k in ('control4_own_vs_legacy','control4_export_vs_own','MASK4_vs_control4_own','MASK4_vs_control4_export'):
    print(k,json.dumps(result[k]),flush=True)
print('REPORT',f,flush=True)
