"""Low-variance test of the level-memory features: (1) one feature at a time, cross-fitted binned additive correction of the honest base prediction (bins x model direction belief);
(2) strongly regularised GBM (ctrl vs ctrl+level).  usage: python lvl3.py REG BASEFILE [--split v2|all]"""
import numpy as np, lightgbm as lgb, sys, os, time
REG = int(sys.argv[1]); BASE = sys.argv[2]; SPLIT = sys.argv[sys.argv.index('--split') + 1] if '--split' in sys.argv else 'v2'
d = np.load(f'/dev/shm/lvl/r{REG}.npz'); seq = d['seq']; row = d['row']; F = d['F']; y = np.clip(d['y'].astype(np.float64), -2, 2); FN = list(d['names'])
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V2 = np.sort(vp[936:]); isv2 = np.isin(seq, V2)
P = np.load(BASE, mmap_mode='r'); p = np.zeros((len(seq), 2), np.float64)
for s in np.unique(seq): i = seq == s; p[i] = np.asarray(P[s])[row[i]].astype(np.float64)
p = np.clip(p, -2, 2); use = isv2 if SPLIT == 'v2' else np.ones(len(seq), bool)
seq = seq[use]; row = row[use]; F = F[use]; y = y[use]; p = p[use]; us = np.unique(seq); W = np.abs(y)
def wp(pp, yy=None, i=None):
    yy = y if yy is None else yy
    if i is not None: pp = pp[i]; yy = yy[i]
    r = []
    for k in (0, 1):
        w = np.abs(yy[:, k]); sw = w.sum(); my = (w * yy[:, k]).sum() / sw; mp = (w * pp[:, k]).sum() / sw
        r.append((w * (yy[:, k] - my) * (pp[:, k] - mp)).sum() / np.sqrt((w * (yy[:, k] - my) ** 2).sum() * (w * (pp[:, k] - mp) ** 2).sum()))
    return float(np.mean(r))
rs = np.random.RandomState(1); fold = rs.permutation(len(us)) % 5; fmap = dict(zip(us, fold)); fo = np.array([fmap[s] for s in seq]); b0 = wp(p)
print(f'r{REG} {os.path.basename(BASE)} split {SPLIT}: rows {len(seq)}, seqs {len(us)}, base {b0:.4f}', flush=True)
# ---------- (1) binned additive corrections, cross-fitted by sequence
dirb = np.digitize(p[:, 0] - p[:, 1], np.quantile(p[:, 0] - p[:, 1], [.2, .4, .6, .8]))      # model's direction belief, 5 bins
def binned(code, nb, shrink=200.0):
    out = p.copy()
    for f in range(5):
        tr = fo != f; te = ~tr
        for k in (0, 1):
            num = np.bincount(code[tr], weights=(W[tr, k] * (y[tr, k] - p[tr, k])), minlength=nb); den = np.bincount(code[tr], weights=W[tr, k], minlength=nb)
            out[te, k] = p[te, k] + (num / (den + shrink))[code[te]]
    return out
ref = wp(binned(dirb, 5)) - b0; print(f'reference (correction by model direction bin only): {ref:+.5f}', flush=True)
res = []
for j, n in enumerate(FN):
    f = F[:, j].astype(np.float64); qs = np.unique(np.quantile(f, np.linspace(0, 1, 9)[1:-1])); fb = np.digitize(f, qs); nb = len(qs) + 1
    g1 = wp(binned(fb, nb)) - b0; g2 = wp(binned(fb * 5 + dirb, nb * 5)) - b0
    res.append((g2 - ref, g1, n, nb))
for g2, g1, n, nb in sorted(res, reverse=True): print(f'   {n:10s} bins {nb}: alone {g1:+.5f}   x direction {g2 + ref:+.5f}  (over reference {g2:+.5f})')
# ---------- (2) regularised GBM
CTRL = ['age', 'lvb', 'lva', 'imb', 'spread', 'mv1', 'mv2', 'mv3', 'mv4', 'zig', 'net8', 'net32']; DROP = ['nstay', 'mlogdur']
LVL = [n for n in FN if n not in CTRL and n not in DROP]
Xc = np.concatenate([p, F[:, [FN.index(n) for n in CTRL]]], 1).astype(np.float32); Xl = np.concatenate([Xc, F[:, [FN.index(n) for n in LVL]]], 1).astype(np.float32); nc = ['p0', 'p1'] + CTRL; nl = nc + LVL
par = dict(objective='regression', learning_rate=.02, num_leaves=8, min_data_in_leaf=10000, feature_fraction=.8, bagging_fraction=.5, bagging_freq=1, lambda_l2=200.0, num_threads=24, verbose=-1, extra_trees=True)
out = {}
for tag, X, nm in (('ctrl', Xc, nc), ('lvl', Xl, nl)):
    oof = {n: np.zeros_like(p) for n in (50, 150, 400)}; imp = np.zeros(len(nm)); t = time.time()
    for f in range(5):
        tr = fo != f; te = ~tr
        for k in (0, 1):
            b = lgb.train(par, lgb.Dataset(X[tr], label=y[tr, k], weight=W[tr, k] + 1e-3, init_score=p[tr, k], feature_name=nm), num_boost_round=400)
            for n in oof: oof[n][te, k] = p[te, k] + b.predict(X[te], num_iteration=n)
            imp += b.feature_importance('gain')
    out[tag] = oof
    print(f'GBM {tag:5s} ({len(nm)} feat, {time.time() - t:.0f}s): ' + '  '.join(f'{n} rounds {wp(np.clip(oof[n], -2, 2)) - b0:+.5f}' for n in oof), flush=True)
    o = np.argsort(-imp)[:14]; print('      top gain: ' + ', '.join(f'{nm[i]} {imp[i] / imp.sum():.3f}' for i in o), flush=True)
for n in (50, 150, 400):
    dl = np.clip(out['lvl'][n], -2, 2); dc = np.clip(out['ctrl'][n], -2, 2)
    print(f'{n} rounds, per fold lvl - ctrl: ' + ' '.join(f'{wp(dl, i=fo == f) - wp(dc, i=fo == f):+.4f}' for f in range(5)))
