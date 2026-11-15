"""Scored-only evaluation for the Nov 9 precision audit.

No GPU work is performed unless --predict is supplied. Baseline caches are read
from /dev/shm but never changed; all new artifacts go to --out on disk.
Examples:
  python evaluate_precision.py --models N9FP_s300 N9FP_s400 --predict --mode own
  python evaluate_precision.py --models N9FP_s300 N9FP_s400 N9FP_s500 N9FP_s600
  python evaluate_precision.py --self-test
"""
from __future__ import annotations
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import sys
import time
import numpy as np

ROOT = Path('/workspace/cx')
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
from cache_guard import expected_provenance, validate_cache, write_provenance
SEEDS = [300, 400, 500, 600, 700, 800, 900, 1000]
UNITS = np.array([.125, .241, .469, .657])

def splits():
    r = np.random.RandomState(0)
    r.permutation(10607)
    p = r.permutation(1873)
    return np.sort(p[:936]), np.sort(p[936:])

def score_moments(m):
    """m has shape (..., 2, 6): w,wy,wy2,wp,wp2,wyp; same global metric."""
    s, sy, sy2, sp, sp2, syp = np.moveaxis(m, -1, 0)
    cov = syp - sy * sp / s
    den = np.sqrt(np.maximum(0, (sy2 - sy * sy / s) * (sp2 - sp * sp / s)))
    corr = cov / np.maximum(den, 1e-30)
    return corr.mean(-1)

def moments(y, p, offsets):
    """Accumulate in float64, separately per sequence and target."""
    out = np.zeros((len(offsets)-1, 2, 6), np.float64)
    for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
        yy = np.clip(np.asarray(y[lo:hi], dtype=np.float64), -2, 2)
        pp = np.clip(np.asarray(p[lo:hi], dtype=np.float64), -2, 2)
        w = np.abs(yy)
        out[i] = np.stack([w.sum(0), (w*yy).sum(0), (w*yy*yy).sum(0),
            (w*pp).sum(0), (w*pp*pp).sum(0), (w*yy*pp).sum(0)], -1)
    return out

def metrics(m, layout):
    n = len(m)
    masks = {'all_valid': np.ones(n, bool), 'V1': layout['v1'], 'V2': layout['v2']}
    if 'v2_clean' in layout:
        masks['V2_clean' + str(int(layout['v2_clean'].sum()))] = layout['v2_clean']
    for r in range(4): masks[f'r{r}'] = layout['regime'] == r
    for c in range(3): masks[f'r3_c{c}'] = (layout['regime'] == 3) & (layout['cluster'] == c)
    masks['r3_noc1'] = (layout['regime'] == 3) & (layout['cluster'] != 1)
    return {k: float(score_moments(m[v].sum(0))) for k, v in masks.items() if v.any()}

def bootstrap_delta(a, b, reps=1000, seed=9011, subset=None):
    if subset is not None: a, b = a[subset], b[subset]
    n = len(a)
    rng = np.random.default_rng(seed)
    result = []
    # Each draw resamples whole independent sequences. The same draw is used for
    # candidate and control; row-level bootstrapping would be invalid here.
    for j in range(0, reps, 100):
        counts = rng.multinomial(n, np.full(n, 1/n), size=min(100,reps-j))
        am = (counts @ a.reshape(n,-1)).reshape(-1,2,6)
        bm = (counts @ b.reshape(n,-1)).reshape(-1,2,6)
        result.append(score_moments(am)-score_moments(bm))
    z = np.concatenate(result)
    return dict(delta=float(score_moments(a.sum(0))-score_moments(b.sum(0))),
        ci95=[float(v) for v in np.quantile(z,[.025,.975])], sd=float(z.std(ddof=1)),
        fraction_delta_nonpositive=float((z<=0).mean()), replicates=reps)

def layout_cache(out,mask_probe=None):
    mp = ROOT/'data/valid_m.npy'; yp = ROOT/'data/valid_y.npy'
    m = np.load(mp,mmap_mode='r'); y = np.load(yp,mmap_mode='r')
    offsets = np.concatenate([[0],np.cumsum(np.count_nonzero(m[:,99:],axis=1),dtype=np.int64)])
    yf = out/'valid_scored_y.npy'; lf=out/'valid_scored_layout.npz'
    if not yf.exists():
        target=np.lib.format.open_memmap(str(yf)+'.partial',mode='w+',dtype=np.float32,shape=(int(offsets[-1]),2))
        for i,(lo,hi) in enumerate(zip(offsets[:-1],offsets[1:])):
            target[lo:hi]=np.asarray(y[i,99:])[np.asarray(m[i,99:],dtype=bool)]
        target.flush(); del target
        Path(str(yf)+'.partial').replace(yf)
    target=np.load(yf,mmap_mode='r')
    assert target.shape==(int(offsets[-1]),2)
    regime=np.argmin(np.abs(np.load(ROOT/'data/valid_unit.npy')[:,None]-UNITS[None]),1)
    cluster=np.load(ROOT/'data/lt_cluster_valid.npy')
    v1,v2=splits(); v1b=np.zeros(len(m),bool);v1b[v1]=True;v2b=~v1b
    layout=dict(offsets=offsets,regime=regime,cluster=cluster,v1=v1b,v2=v2b)
    if mask_probe is not None:
        mask_probe=Path(mask_probe)
        with np.load(mask_probe) as z: excluded=np.asarray(z['te'])
        assert excluded.ndim==1 and np.issubdtype(excluded.dtype,np.integer)
        assert len(np.unique(excluded))==len(excluded)
        assert np.isin(excluded,v2).all(), 'Mask selection probe must be a subset of V2.'
        clean=v2b.copy();clean[excluded]=False
        assert not clean[excluded].any() and int(clean.sum())+len(excluded)==len(v2)
        layout['v2_clean']=clean
        split_meta=dict(source=str(mask_probe),key='te',excluded_ids=excluded.tolist(),
            excluded_count=len(excluded),V2_count=len(v2),clean_count=int(clean.sum()),
            excluded_ids_sha256=hashlib.sha256(excluded.astype(np.int64).tobytes()).hexdigest())
        (out/'mask_selection_split.json').write_text(json.dumps(split_meta,indent=2)+'\n')
    if lf.exists():
        with np.load(lf) as old: assert np.array_equal(old['offsets'],offsets), 'Scored layout changed.'
    with open(str(lf)+'.partial','wb') as f: np.savez(f,**layout)
    Path(str(lf)+'.partial').replace(lf)
    return target,m,layout

def baseline(out,m,offsets,seed):
    f=out/f'LE8T_s{seed}.legacy.scored.npy'
    if not f.exists():
        source=Path(f'/dev/shm/q_LE8T_s{seed}.npz')
        if not source.exists(): raise FileNotFoundError(source)
        with np.load(source) as z: p=z['v']
        assert p.shape==(1873,20000,2)
        q=np.lib.format.open_memmap(str(f)+'.partial',mode='w+',dtype=np.float16,shape=(int(offsets[-1]),2))
        for i,(lo,hi) in enumerate(zip(offsets[:-1],offsets[1:])):
            q[lo:hi]=p[i,99:][np.asarray(m[i,99:],dtype=bool)]
        q.flush();del q,p
        Path(str(f)+'.partial').replace(f)
    return np.load(f,mmap_mode='r')

def checkpoint_prediction(out,m,offsets,name,variant,predict,bs,chunk):
    f=out/f'{name}.{variant}.scored.npy'
    if f.exists():
        expected=expected_provenance(ROOT,name,variant,bs,chunk,offsets)
        if not predict:
            # Scoring an existing historical artifact does not rerun current
            # model code. Keep its recorded code hashes in the report, while
            # still enforcing checkpoint, precision, batch and layout identity.
            expected.pop('common_sha256')
            expected.pop('precision_patch_sha256')
        return validate_cache(f,expected)
    if not predict: return None
    expected=expected_provenance(ROOT,name,variant,bs,chunk,offsets)
    import torch
    import common
    from precision import install_precision
    sidecar=ROOT/'runs'/f'{name}.precision.json'
    meta=json.loads(sidecar.read_text())
    same_precision=not bool(meta['eval_amp'])
    equivalent=out/f'{name}.{"own" if variant=="export" else "export"}.scored.npy'
    if same_precision and equivalent.exists():
        equivalent_variant='own' if variant=='export' else 'export'
        validate_cache(equivalent,expected_provenance(ROOT,name,equivalent_variant,bs,chunk,offsets))
        os.link(equivalent,f)
        write_provenance(f,expected)
        return validate_cache(f,expected)
    mode=meta['mode']; amp=meta['eval_amp'] if variant=='own' else False
    install_precision(mode,amp)
    common.FASTSCAN[0]=True
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    ck=torch.load(ROOT/'runs'/f'{name}.pt',map_location='cpu',weights_only=False)
    model=common.Net(ck['dscale'],**ck['cfg']).cuda();model.load_state_dict(ck['sd']);model.eval()
    x=np.load(ROOT/'data/valid_x.npy',mmap_mode='r')
    q=np.lib.format.open_memmap(str(f)+'.partial',mode='w+',dtype=np.float32,shape=(int(offsets[-1]),2))
    start=time.monotonic()
    for begin in range(0,len(x),bs):
        ids=np.arange(begin,min(begin+bs,len(x)))
        pred=common.predict(model,x,ids,bs=bs,chunk=chunk)
        for j,i in enumerate(ids):
            q[offsets[i]:offsets[i+1]]=pred[j,99:][np.asarray(m[i,99:],dtype=bool)]
        if begin==0 or begin//bs%25==0:
            print(json.dumps(dict(event='prediction_progress',name=name,variant=variant,
                done=int(ids[-1]+1),total=len(x),seconds=round(time.monotonic()-start,1))),flush=True)
    q.flush();del q,model
    torch.cuda.empty_cache()
    Path(str(f)+'.partial').replace(f)
    write_provenance(f,expected)
    return validate_cache(f,expected)

def mean_pred(items):
    result=np.zeros(items[0].shape,np.float32)
    for p in items: result+=p
    result/=len(items)
    return result

def self_test():
    rng=np.random.default_rng(42); n=7; per=11
    y=rng.normal(size=(n*per,2));p=y*.3+rng.normal(size=y.shape)
    offsets=np.arange(n+1)*per
    mm=moments(y,p,offsets)
    yy=np.clip(y,-2,2);pp=np.clip(p,-2,2);w=np.abs(yy)
    yc=yy-(w*yy).sum(0)/w.sum(0);pc=pp-(w*pp).sum(0)/w.sum(0)
    direct=((w*yc*pc).sum(0)/np.sqrt((w*yc*yc).sum(0)*(w*pc*pc).sum(0))).mean()
    assert abs(score_moments(mm.sum(0))-direct)<1e-14
    b=bootstrap_delta(mm,mm,reps=25)
    assert b['delta']==0 and b['ci95']==[0,0]
    print('SELF_TEST_OK: global weighted correlation and paired sequence bootstrap')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--models',nargs='*',default=[])
    ap.add_argument('--out',type=Path,default=ROOT/'handoff/nov09/results')
    ap.add_argument('--predict',action='store_true')
    ap.add_argument('--mode',choices=['own','export','both'],default='own')
    ap.add_argument('--bs',type=int,default=4);ap.add_argument('--chunk',type=int,default=1000)
    ap.add_argument('--bootstrap',type=int,default=1000)
    ap.add_argument('--report',default='precision_report.json')
    ap.add_argument('--mask-probe',type=Path,default=ROOT/'handoff/nov09_eval/selection_features.npz',
        help='Exclude this NPZ te split from the additional clean V2 metric, when present.')
    ap.add_argument('--self-test',action='store_true')
    a=ap.parse_args()
    if a.self_test: self_test();return
    a.out.mkdir(parents=True,exist_ok=True)
    mask_probe=a.mask_probe if a.mask_probe.exists() else None
    y,mask,layout=layout_cache(a.out,mask_probe);offsets=layout['offsets']
    base=[baseline(a.out,mask,offsets,s) for s in SEEDS]
    b8=mean_pred(base);bm8=moments(y,b8,offsets)
    b4a=mean_pred(base[:4]);bm4a=moments(y,b4a,offsets)
    bm4b=moments(y,mean_pred(base[4:]),offsets)
    result={'prediction_provenance':{},'baseline':{'ensemble8':metrics(bm8,layout),'first4_s300_s600':metrics(bm4a,layout),
        'last4_s700_s1000':metrics(bm4b,layout)},'models':{},'ensembles':{},
        'notes':['Only scored rows >=99; prediction and target clipping at +/-2; global metric.',
        'Bootstrap resamples independent sequences and does not quantify training-seed uncertainty.',
        'Legacy baseline predictions retain the historical bf16 evaluation; own uses training precision.',
        'Read-only scoring retains recorded prediction-code hashes; --predict requires current code hashes.',
        'V1 has been used for selection; V2 is the cleaner comparison.']}
    if 'v2_clean' in layout:
        result['mask_selection_split']=json.loads((a.out/'mask_selection_split.json').read_text())
        result['notes'].append('Mask weighting variant was chosen using 200 V2 probe sequences; V2_clean737 excludes them.')
    for s,p in zip(SEEDS,base):result['models'][f'LE8T_s{s}.legacy']=metrics(moments(y,p,offsets),layout)
    variants=['own','export'] if a.mode=='both' else [a.mode]
    grouped={}
    for name in a.models:
        for variant in variants:
            p=checkpoint_prediction(a.out,mask,offsets,name,variant,a.predict,a.bs,a.chunk)
            if p is None:
                print(json.dumps(dict(event='cache_missing',name=name,variant=variant)),flush=True);continue
            key=f'{name}.{variant}'
            result['prediction_provenance'][key]=json.loads(Path(str(a.out/f'{name}.{variant}.scored.npy')+'.provenance.json').read_text())
            result['models'][key]=metrics(moments(y,p,offsets),layout)
            group=re.sub(r'_s\d+$','',name)+'.'+variant
            grouped.setdefault(group,[]).append((name,p))
    for group,items in grouped.items():
        p=mean_pred([v for _,v in items]);mm=moments(y,p,offsets)
        entry={'members':[n for n,_ in items],'metrics':metrics(mm,layout)}
        for tag,ctrl in [('vs_legacy8',bm8),('vs_legacy4_s300_s600',bm4a),('vs_legacy4_s700_s1000',bm4b)]:
            entry[tag]={'delta_by_slice':{k:v-metrics(ctrl,layout)[k] for k,v in entry['metrics'].items()}}
            if a.bootstrap>0:
                entry[tag]['all_valid']=bootstrap_delta(mm,ctrl,a.bootstrap)
                entry[tag]['V2']=bootstrap_delta(mm,ctrl,a.bootstrap,subset=layout['v2'])
                if 'v2_clean' in layout:
                    clean_name='V2_clean'+str(int(layout['v2_clean'].sum()))
                    entry[tag][clean_name]=bootstrap_delta(mm,ctrl,a.bootstrap,subset=layout['v2_clean'])
        entry['mixed_with_legacy8']={}
        for weight in [.25,.5]:
            mixed=(1-weight)*b8+weight*p
            met=metrics(moments(y,mixed,offsets),layout)
            entry['mixed_with_legacy8'][str(weight)]={'metrics':met,
                'delta_by_slice':{k:v-result['baseline']['ensemble8'][k] for k,v in met.items()}}
        result['ensembles'][group]=entry
        print(json.dumps(dict(event='ensemble_result',group=group,**entry)),flush=True)
    f=a.out/a.report
    f.write_text(json.dumps(result,indent=2)+'\n')
    print('REPORT '+str(f),flush=True)

if __name__=='__main__':main()
