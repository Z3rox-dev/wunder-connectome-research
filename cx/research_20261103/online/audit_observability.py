"""Audit proposed 10/100-row delayed-label observability; diagnostic ONLY.
No outputs of this script are deployable features. Future x is used only to test
whether a return proxy reconstructs an already-realized historical target.
Training fit: deterministic subset of common.splits()['fit']; hyperparameters on
V1 only; final fixed evaluation on V2. Memory is bounded by one sequence.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import argparse, hashlib, json
from pathlib import Path
import numpy as np

ROOT = Path('/workspace/cx')
OUT = Path(__file__).resolve().parent
HORIZONS = (10, 100)
ALPHAS = (0.01, 1., 100., 10000.)

def weighted_corr(y, p):
    y = np.clip(np.asarray(y, np.float32).astype(np.float64), -2., 2.)
    p = np.clip(np.asarray(p, np.float32).astype(np.float64), -2., 2.)
    w = np.abs(y)
    sw = w.sum()
    if sw < 1e-8: return 0.
    yc = y - np.dot(w, y) / sw
    pc = p - np.dot(w, p) / sw
    vy, vp = np.dot(w, yc*yc)/sw, np.dot(w, pc*pc)/sw
    if vy <= 1e-16 or vp <= 1e-16: return 0.
    return float(np.clip(np.dot(w, yc*pc)/sw/np.sqrt(vy*vp), -1., 1.))

def future_all_unchanged(x, h):
    changed = np.r_[False, np.any(x[1:] != x[:-1], axis=1)]
    cs = np.cumsum(changed, dtype=np.int64)
    return cs[h:] == cs[:-h]

def make_splits(ntrain=128, nv1=96, nv2=128):
    rng = np.random.RandomState(0)
    tp = rng.permutation(10607)
    vp = rng.permutation(1873)
    sample = np.random.RandomState(20261103)
    return dict(train=np.sort(sample.choice(np.sort(tp[400:]), ntrain, False)),
                v1=np.sort(sample.choice(np.sort(vp[:936]), nv1, False)),
                v2=np.sort(sample.choice(np.sort(vp[936:]), nv2, False)))

def collect(name, ids):
    stem = 'train' if name == 'train' else 'valid'
    xarr = np.load(ROOT/'data'/f'{stem}_x.npy', mmap_mode='r')
    yarr = np.load(ROOT/'data'/f'{stem}_y.npy', mmap_mode='r')
    marr = None if stem == 'train' else np.load(ROOT/'data'/'valid_m.npy', mmap_mode='r')
    counts = {str(h): dict(rows=0, unchanged_price=0, unchanged_i0=0, no_a6_event=0,
              nonzero_target_on_unchanged_price=[0,0], nonzero_target_on_unchanged_i0=[0,0],
              nonzero_target_on_no_a6_event=[0,0], same_delayed_target=[0,0]) for h in HORIZONS}
    target_changes = quote_events = changes_at_quote = 0
    runs = []
    features = {h: [] for h in HORIZONS}
    labels = {h: [] for h in HORIZONS}
    for j, i in enumerate(ids):
        x = np.asarray(xarr[int(i)], np.float32)
        y = np.asarray(yarr[int(i)], np.float64)
        mask = np.ones(len(y), bool) if marr is None else np.array(marr[int(i)], copy=True)
        mask[:99] = False
        ev = x[:,110] < -5
        change = np.r_[False, np.any(np.abs(y[1:] - y[:-1]) > 1e-6, axis=1)]
        target_changes += int(change[1:].sum()); quote_events += int(ev[1:].sum())
        changes_at_quote += int((change[1:] & ev[1:]).sum())
        starts = np.flatnonzero(np.r_[True, change[1:], True]); runs.extend(np.diff(starts).tolist())
        for h in HORIZONS:
            m = mask[:-h]
            no_price = future_all_unchanged(x[:,:22], h)
            no_i0 = future_all_unchanged(x[:,:52], h)
            cs = np.cumsum(ev, dtype=np.int64); no_event = cs[h:] == cs[:-h]
            c = counts[str(h)]; c['rows'] += int(m.sum())
            for key, v in [('unchanged_price', no_price), ('unchanged_i0', no_i0), ('no_a6_event', no_event)]:
                use = v & m; c[key] += int(use.sum())
                c['nonzero_target_on_'+key] = (np.array(c['nonzero_target_on_'+key]) + (np.abs(y[:-h][use]) > 1e-6).sum(0)).tolist()
            c['same_delayed_target'] = (np.array(c['same_delayed_target']) + ((np.abs(y[:-h]-y[h:]) < 1e-6)&m[:,None]).sum(0)).tolist()
            # Predetermined uniform thinning bounds work; no target-based selection.
            rows = np.flatnonzero(m)[::8]
            f = x[rows+h,:22] - x[rows,:22]
            features[h].append(f)
            labels[h].append(y[rows])
        if (j+1)%32 == 0: print(name, j+1, 'sequences', flush=True)
    audit = dict(sequence_count=len(ids), indices=ids.tolist(), scored_or_train_rows_by_horizon=counts,
                 target_changes=target_changes, a6_quote_events=quote_events, target_changes_at_a6_event=changes_at_quote,
                 target_run_quantiles=np.quantile(runs,[0.1,0.5,0.9,0.99]).tolist())
    return ({h: np.concatenate(v).astype(np.float64) for h,v in features.items()},
            {h: np.concatenate(v) for h,v in labels.items()}, audit)

def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--train',type=int,default=128); parser.add_argument('--v1',type=int,default=96); parser.add_argument('--v2',type=int,default=128)
    args=parser.parse_args(); ids=make_splits(args.train,args.v1,args.v2)
    train, ty, ta = collect('train',ids['train'])
    v1, v1y, a1 = collect('v1',ids['v1'])
    result = dict(protocol='Train-only affine fit, regularization chosen using V1, fixed V2 audit; random sequence holdouts, NOT chronological',
                  warning='Regression future-price features are observability diagnostics, never causal prediction features. Failure of this linear decoder does not prove nonlinear impossibility.',
                  data_shapes={}, audits=dict(train=ta,v1=a1), ridge={})
    for stem in ('train_x','train_y','train_pm','valid_x','valid_y','valid_m'):
        a=np.load(ROOT/'data'/f'{stem}.npy',mmap_mode='r'); result['data_shapes'][stem]=dict(shape=a.shape,dtype=str(a.dtype))
    selected={}
    for h in HORIZONS:
        mu=train[h].mean(0); sd=np.maximum(train[h].std(0),1e-6)
        f=np.column_stack([(train[h]-mu)/sd,np.ones(len(train[h]))]); fv=np.column_stack([(v1[h]-mu)/sd,np.ones(len(v1[h]))])
        cross=f.T@f; rhs=f.T@ty[h]
        vals=[]
        for alpha in ALPHAS:
            reg=np.eye(len(cross))*alpha; reg[-1,-1]=0.
            coef=np.linalg.solve(cross+reg,rhs)
            pred=fv@coef
            scores=[weighted_corr(v1y[h][:,k],pred[:,k]) for k in range(2)]
            vals.append((float(np.mean(scores)),alpha,coef,scores))
        best=max(vals,key=lambda item:item[0]); selected[h]=(mu,sd,best[2])
        result['ridge'][str(h)]=dict(chosen_alpha=best[1],v1_wp=best[3],v1_rows=len(fv),
                                  all_v1_candidates=[dict(alpha=a,wp=s) for _,a,_,s in vals])
    del train, ty, v1, v1y
    v2,v2y,a2=collect('v2',ids['v2']); result['audits']['v2']=a2
    for h in HORIZONS:
        mu,sd,coef=selected[h]; f=np.column_stack([(v2[h]-mu)/sd,np.ones(len(v2[h]))]); pred=f@coef
        result['ridge'][str(h)].update(v2_rows=len(f),v2_wp=[weighted_corr(v2y[h][:,k],pred[:,k]) for k in range(2)],
                     v2_r2=[float(1-np.sum((v2y[h][:,k]-pred[:,k])**2)/np.sum((v2y[h][:,k]-v2y[h][:,k].mean())**2)) for k in range(2)])
    result['code_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (OUT/'observability_results.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result['ridge'],indent=2),flush=True)

if __name__=='__main__': main()
