"""GBM residual corrector on top of an honest base prediction: do the level-memory features (lvl1.py) carry information the models do not use?
usage: python lvl2.py REG BASEFILE [--split v2|all] [--rounds N]     5-fold by sequence, weighted Pearson (clip 2, w=|y|) of base vs base+GBM(ctrl) vs base+GBM(ctrl+level)."""
import numpy as np, lightgbm as lgb, sys, os, time
sys.path.insert(0, '/workspace/cx')
REG = int(sys.argv[1]); BASE = sys.argv[2]; SPLIT = sys.argv[sys.argv.index('--split') + 1] if '--split' in sys.argv else 'v2'; NR = int(sys.argv[sys.argv.index('--rounds') + 1]) if '--rounds' in sys.argv else 300
d = np.load(f'/dev/shm/lvl/r{REG}.npz'); seq = d['seq']; row = d['row']; F = d['F']; y = np.clip(d['y'].astype(np.float64), -2, 2); FN = list(d['names'])
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V1 = np.sort(vp[:936]); V2 = np.sort(vp[936:]); isv2 = np.isin(seq, V2)
P = np.load(BASE, mmap_mode='r'); us = np.unique(seq); p = np.zeros((len(seq), 2), np.float64)
for s in us: i = seq == s; p[i] = np.asarray(P[s])[row[i]].astype(np.float64)
p = np.clip(p, -2, 2)
def wp(pp, yy):
    r = []
    for k in (0, 1):
        w = np.abs(yy[:, k]); sw = w.sum(); my = (w * yy[:, k]).sum() / sw; mp = (w * pp[:, k]).sum() / sw
        r.append((w * (yy[:, k] - my) * (pp[:, k] - mp)).sum() / np.sqrt((w * (yy[:, k] - my) ** 2).sum() * (w * (pp[:, k] - mp) ** 2).sum()))
    return float(np.mean(r))
print(f'r{REG} base {os.path.basename(BASE)}: rows {len(seq)}, seqs {len(us)}; base score V1 {wp(p[~isv2], y[~isv2]):.4f}  V2 {wp(p[isv2], y[isv2]):.4f}', flush=True)
use = isv2 if SPLIT == 'v2' else np.ones(len(seq), bool)
seq = seq[use]; row = row[use]; F = F[use]; y = y[use]; p = p[use]; us = np.unique(seq)
CTRL = ['age', 'lvb', 'lva', 'imb', 'spread', 'mv1', 'mv2', 'mv3', 'mv4', 'zig', 'net8', 'net32', 'nstay', 'mlogdur']
LVL = [n for n in FN if n not in CTRL]
ci = [FN.index(n) for n in CTRL]; li = [FN.index(n) for n in LVL]
Xc = np.concatenate([p, F[:, ci]], 1).astype(np.float32); Xl = np.concatenate([p, F[:, ci], F[:, li]], 1).astype(np.float32)
nc = ['p0', 'p1'] + CTRL; nl = nc + LVL
rs = np.random.RandomState(1); fold = rs.permutation(len(us)) % 5; fmap = dict(zip(us, fold)); fo = np.array([fmap[s] for s in seq])
par = dict(objective='regression', learning_rate=.03, num_leaves=63, min_data_in_leaf=400, feature_fraction=.7, bagging_fraction=.7, bagging_freq=1, lambda_l2=20.0, num_threads=24, verbose=-1)
res = {}
for tag, X, nm in (('ctrl', Xc, nc), ('lvl', Xl, nl)):
    oof = {n: np.zeros_like(p) for n in (100, 200, NR)}; imp = np.zeros(len(nm)); t = time.time()
    for f in range(5):
        tr = fo != f; te = ~tr
        for k in (0, 1):
            w = np.abs(y[tr, k]) + 1e-3
            ds = lgb.Dataset(X[tr], label=y[tr, k], weight=w, init_score=p[tr, k], feature_name=nm, free_raw_data=False)
            b = lgb.train(par, ds, num_boost_round=NR)
            for n in oof: oof[n][te, k] = p[te, k] + b.predict(X[te], num_iteration=n)
            imp += b.feature_importance('gain')
    res[tag] = oof
    print(f'{tag:5s} ({len(nm)} feat, {time.time() - t:.0f}s): base {wp(p, y):.4f} -> ' + '  '.join(f'{n} rounds {wp(np.clip(oof[n], -2, 2), y):.4f} ({wp(np.clip(oof[n], -2, 2), y) - wp(p, y):+.4f})' for n in oof), flush=True)
    o = np.argsort(-imp)[:16]; print('      top gain: ' + ', '.join(f'{nm[i]} {imp[i] / imp.sum():.3f}' for i in o), flush=True)
# per-fold paired difference lvl - ctrl and by age cell
dl = np.clip(res['lvl'][NR], -2, 2); dc = np.clip(res['ctrl'][NR], -2, 2)
print('per fold lvl - ctrl: ' + ' '.join(f'{wp(dl[fo == f], y[fo == f]) - wp(dc[fo == f], y[fo == f]):+.4f}' for f in range(5)) + '   | lvl - base: ' + ' '.join(f'{wp(dl[fo == f], y[fo == f]) - wp(p[fo == f], y[fo == f]):+.4f}' for f in range(5)))
age = np.expm1(F[:, FN.index('age')]); ed = [0, 5, 20, 100, 300, 1000, 10 ** 9]
for a, b_ in zip(ed[:-1], ed[1:]):
    i = (age >= a) & (age < b_)
    if i.sum() > 2000: print(f'   age {a}-{b_}: weight share {np.abs(y[i]).sum() / np.abs(y).sum():.3f}  base {wp(p[i], y[i]):.4f}  ctrl {wp(dc[i], y[i]):.4f}  lvl {wp(dl[i], y[i]):.4f}')
