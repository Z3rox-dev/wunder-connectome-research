"""Diagnose target/future-dependent selection; never used at inference.

The causal mask checkpoint is fixed and was fitted on V1. The diagnostic fits
only V1 and evaluates V2, so V2 mask labels do not enter any fitted parameter.
Mask features include future information only to construct TRAINING weights.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'TORCH_NT'):
    os.environ[key] = '1'
import numpy as np
from scipy.special import expit, logit
import torch
sys.path.insert(0, '/workspace/cx')
from common import Net, splits

OUT = Path(__file__).resolve().parent
D = Path('/workspace/cx/data')
L = 20000
UNITS = np.array([.125, .241, .469, .657])


def time_to_event(ev):
    t = np.arange(len(ev))
    future = np.minimum.accumulate(np.where(ev, t, len(ev))[::-1])[::-1]
    past = np.maximum.accumulate(np.where(ev, t, -1))
    return future - t, t - past


def features(x, y, pm, unit, idx):
    """Return causal C, label Y and future F blocks with stable column names."""
    reg = np.argmin(abs(UNITS - unit))
    values, names, groups = [], [], []

    def add(a, name, group):
        values.append(np.asarray(a)[idx]); names.append(name); groups.append(group)

    add(logit(np.clip(pm, 1e-5, 1 - 1e-5)), 'logit_pm', 'C')
    add(np.full(L, reg), 'regime', 'C')
    for j in range(104, 112):
        add(x[:, j], 'a%d' % (j - 104), 'C')
    for j in (109, 110):
        ev = x[:, j] < -5
        future, past = time_to_event(ev)
        add(np.log1p(past), 'past_event_%d' % j, 'C')
        # Future starts strictly after current row; at a quote event the current
        # target already belongs to the new interval.
        fn = np.r_[future[1:] + 1, 1]
        add(np.log1p(fn), 'future_event_%d' % j, 'F')
        cs = np.r_[0, np.cumsum(ev)]
        t = np.arange(L)
        for h in (16, 64, 256, 1024):
            hi = np.minimum(t + h + 1, L)
            cnt = cs[hi] - cs[t + 1]
            add(np.log1p(cnt), 'next_event_count_%d_%d' % (j, h), 'F')
    yy = y / unit
    for k in range(2):
        add(np.clip(yy[:, k], -32, 32), 'target_tick_%d' % k, 'Y')
        add(np.minimum(abs(yy[:, k]), 32), 'target_abs_%d' % k, 'Y')
    add(np.clip(yy.sum(1), -32, 32), 'target_sum', 'Y')
    add(np.clip(yy[:, 0] - yy[:, 1], -32, 32), 'target_difference', 'Y')
    for h in (1, 4, 16, 64, 256):
        ii = np.minimum(np.arange(L) + h, L - 1)
        for j in (104, 106, 107, 108, 110):
            add(x[ii, j], 'future_a%d_%d' % (j - 104, h), 'F')
        add(np.linalg.norm(x[ii, :22] - x[:, :22], axis=1), 'future_price_norm_%d' % h, 'F')
    return np.stack(values, 1).astype(np.float32), names, groups


def mask_model():
    ck = torch.load('/workspace/cx/runs/mask.pt', map_location='cpu', weights_only=False)
    model = Net(ck['dscale'], **ck['cfg']).cuda().eval()
    model.load_state_dict(ck['sd'])
    return model


@torch.no_grad()
def predict_mask(model, xx):
    st = None
    out = []
    for j in range(0, L, 5000):
        x = torch.as_tensor(np.asarray(xx[:, j:j+5000]), device='cuda').float()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            y, st = model(x, st)
        out.append(y[..., 0].float().sigmoid().cpu().numpy())
    return np.concatenate(out, 1)


def build(args):
    x = np.load(D/'valid_x.npy', mmap_mode='r')
    y = np.load(D/'valid_y.npy', mmap_mode='r')
    m = np.load(D/'valid_m.npy', mmap_mode='r')
    units = np.load(D/'valid_unit.npy')
    sp = splits()
    rng = np.random.default_rng(901109)
    tr = np.sort(rng.choice(sp['v1'], min(args.ntrain, len(sp['v1'])), replace=False))
    te = np.sort(rng.choice(sp['v2'], min(args.ntest, len(sp['v2'])), replace=False))
    seqs = np.r_[tr, te]
    idx = np.arange(99, L, args.stride)
    model = mask_model()
    F, M, S, B, Y = [], [], [], [], []
    for begin in range(0, len(seqs), 8):
        ids = seqs[begin:begin+8]
        xb = np.asarray(x[ids])
        pb = predict_mask(model, xb)
        for i, s in enumerate(ids):
            f, names, groups = features(xb[i].astype(np.float32), y[s], pb[i], units[s], idx)
            F.append(f); M.append(np.asarray(m[s, idx])); S.append(np.full(len(idx), s))
            B.append(pb[i, idx]); Y.append(np.asarray(y[s, idx]))
        if begin % 64 == 0:
            print('BUILD', begin, '/', len(seqs), 'gpu_mb', torch.cuda.max_memory_allocated()/2**20, flush=True)
    np.savez(OUT/'selection_features.npz', F=np.concatenate(F), M=np.concatenate(M),
             S=np.concatenate(S), B=np.concatenate(B), Y=np.concatenate(Y),
             tr=tr, te=te, names=np.asarray(names), groups=np.asarray(groups))
    print('BUILD_DONE', flush=True)


def metrics(mask, p):
    from sklearn.metrics import roc_auc_score, log_loss
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return dict(auc=float(roc_auc_score(mask, p)), logloss=float(log_loss(mask, p)),
                brier=float(np.mean((mask-p)**2)), mean=float(np.mean(p)))


def fit(args):
    import lightgbm as lgb
    z = np.load(OUT/'selection_features.npz')
    F, M, S, B = z['F'], z['M'].astype(float), z['S'], z['B']
    tr = np.isin(S, z['tr']); te = ~tr
    g, names = z['groups'], z['names']
    results = {'causal_mask': metrics(M[te], B[te])}
    print('BASE', results, flush=True)
    reg = F[:, 1].astype(int)
    params = dict(objective='binary', learning_rate=.04, num_leaves=15,
                  min_data_in_leaf=1500, lambda_l2=20, max_bin=63,
                  feature_fraction=1.0, verbosity=-1, num_threads=2,
                  seed=901109, deterministic=True, force_col_wise=True)
    scores = {'causal_mask': B[te]}
    for tag in ('C', 'CY', 'CF', 'CYF'):
        col = np.flatnonzero(np.isin(g, list(tag)))
        ds = lgb.Dataset(F[tr][:, col], label=M[tr], init_score=logit(np.clip(B[tr],1e-5,1-1e-5)),
                         feature_name=names[col].tolist())
        bst = lgb.train(params, ds, num_boost_round=args.trees)
        delta = bst.predict(F[te][:, col], raw_score=True)
        p = expit(logit(np.clip(B[te],1e-5,1-1e-5)) + delta)
        scores[tag] = p
        results[tag] = metrics(M[te], p)
        results[tag]['per_regime'] = {
            str(r): metrics(M[te][reg[te]==r], p[reg[te]==r]) for r in range(4)}
        bst.save_model(str(OUT/f'selection_{tag}.txt'))
        np.save(OUT/f'selection_{tag}_columns.npy', col)
        print(tag, results[tag], flush=True)
    results['rows'] = {'train': int(tr.sum()), 'test': int(te.sum()),
                       'train_seq': int(len(z['tr'])), 'test_seq': int(len(z['te'])),
                       'mask_rate_test': float(M[te].mean())}
    json.dump(results, open(OUT/'selection_metrics.json','w'), indent=2)
    np.savez(OUT/'selection_predictions.npz', M=M[te], S=S[te], R=reg[te], **scores)
    print('FIT_DONE', flush=True)


def generate(args):
    """Use V1-fitted selector on train only. Valid labels/masks stay untouched."""
    import lightgbm as lgb
    z = np.load(OUT/'selection_features.npz')
    col = np.load(OUT/f'selection_{args.tag}_columns.npy')
    bst = lgb.Booster(model_file=str(OUT/f'selection_{args.tag}.txt'))
    x = np.load(D/'train_x.npy',mmap_mode='r')
    y = np.load(D/'train_y.npy',mmap_mode='r')
    pm = np.load(D/'train_pm.npy',mmap_mode='r')
    unit = np.load(D/'train_unit.npy')
    dest = Path(args.output)
    if dest.exists():
        raise FileExistsError(dest)
    out = np.lib.format.open_memmap(str(dest)+'.partial', mode='w+', dtype=np.float16, shape=pm.shape)
    ii = np.arange(L)
    counts = np.zeros(4, dtype=np.int64)
    old_sum = np.zeros(4); new_sum = np.zeros(4); diff_square = np.zeros(4)
    for s in range(len(x)):
        pp = np.asarray(pm[s],np.float32)
        f, names, groups = features(np.asarray(x[s],np.float32),y[s],pp,unit[s],ii)
        delta = bst.predict(f[:,col], raw_score=True, num_threads=2)
        newp = expit(logit(np.clip(pp,1e-5,1-1e-5)) + args.strength*delta)
        assert np.isfinite(newp).all() and (newp>=0).all() and (newp<=1).all()
        out[s] = newp
        r = np.argmin(abs(UNITS-unit[s]))
        counts[r] += L; old_sum[r] += pp.sum(); new_sum[r] += newp.sum()
        diff_square[r] += np.square(newp-pp).sum()
        if s % 256 == 0:
            out.flush()
            print('GENERATE',s,'/',len(x),'mass_ratio',np.round(new_sum/np.maximum(old_sum,1e-8),4).tolist(),flush=True)
    out.flush(); del out
    os.rename(str(dest)+'.partial',dest)
    sources = [OUT/'selection_probe.py', OUT/f'selection_{args.tag}.txt',
               OUT/f'selection_{args.tag}_columns.npy', Path('/workspace/cx/runs/mask.pt')]
    provenance = {'method':'residual_logit', 'tag':args.tag, 'strength':args.strength,
               'mask_base':'runs/mask.pt', 'fit_seqs':'valid V1 only',
               'fit_ids':z['tr'].tolist(), 'diagnostic_test_ids':z['te'].tolist(),
               'sources_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
               'rows_per_regime':counts.tolist(), 'old_mean':(old_sum/counts).tolist(),
               'new_mean':(new_sum/counts).tolist(), 'rms_change':np.sqrt(diff_square/counts).tolist(),
               'output':str(dest)}
    json.dump(provenance,open(str(dest)+'.json','w'),indent=2)
    print('SUMMARY',json.dumps(provenance),flush=True)
    print('GENERATE_DONE',dest,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['build','fit','generate'])
    p.add_argument('--ntrain',type=int,default=384);p.add_argument('--ntest',type=int,default=200)
    p.add_argument('--stride',type=int,default=16);p.add_argument('--trees',type=int,default=150)
    p.add_argument('--tag',default='CYF');p.add_argument('--strength',type=float,default=1)
    p.add_argument('--output',default=str(D/'train_pm_nov09_cyf.npy'))
    args=p.parse_args()
    {'build':build,'fit':fit,'generate':generate}[args.mode](args)
