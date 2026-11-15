"""Metric-domain test: regularised GBM corrector of the honest belief on SCORED rows of V1, with and without the causal mask probability.
target y_k, init_score p_k, weights |y_k|; 4-fold by sequence; weighted Pearson (official form) of base / ctrl / +pm and a paired bootstrap over sequences.   usage: sel3.py REG"""
import numpy as np, lightgbm as lgb, sys
D = '/workspace/cx/data/'; L, WARM = 20000, 99; REG = int(sys.argv[1]); HALF = sys.argv[2] if len(sys.argv) > 2 else 'v1'
UN = np.array([.125, .241, .469, .657]); U = np.load(D + 'valid_unit.npy'); RV = np.argmin(np.abs(U[:, None] - UN[None]), 1)
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V1 = np.sort(vp[:936]); V2 = np.sort(vp[936:]); seqs = [s for s in (V1 if HALF == 'v1' else V2) if RV[s] == REG]
X = np.load(D + 'valid_x.npy', mmap_mode='r'); Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); P = np.load('/dev/shm/tch/valid_tchCTF.npy', mmap_mode='r')
PM = np.load(D + ('valid_pm_fromv2.npy' if HALF == 'v1' else 'valid_pm_fromv1.npy'), mmap_mode='r')
rows = []; pos = np.arange(L)
for s in seqs:
    a6 = np.asarray(X[s][:, 110]).astype(np.float32) < -5; last = np.maximum.accumulate(np.where(a6, pos, -1)); age = np.where(last >= 0, pos - last, 9999)
    m = np.asarray(M[s]).copy(); m[:WARM] = False; i = np.flatnonzero(m)
    if len(i) == 0: continue
    pm = np.asarray(PM[s]).astype(np.float32).reshape(L, -1)[:, 0]; lp = np.log(np.clip(pm, 1e-4, 1)); c = np.concatenate([[0], np.cumsum(lp)])
    m5 = (c[i + 1] - c[np.maximum(i - 4, 0)]) / np.minimum(i + 1, 5); m20 = (c[i + 1] - c[np.maximum(i - 19, 0)]) / np.minimum(i + 1, 20)
    rows.append(np.column_stack([np.full(len(i), s), np.asarray(Y[s])[i].astype(np.float32), np.asarray(P[s])[i].astype(np.float32), np.log1p(age[i]), lp[i], m5, m20, lp[i] - lp[np.maximum(i - 5, 0)]]))
A = np.concatenate(rows); seq = A[:, 0].astype(int); y = np.clip(A[:, 1:3].astype(np.float64), -2, 2); p = np.clip(A[:, 3:5].astype(np.float64), -2, 2); us = np.unique(seq); si = np.searchsorted(us, seq); fo = (np.random.RandomState(1).permutation(len(us)) % 4)[si]
B = np.column_stack([p, p[:, 0] - p[:, 1], p[:, 0] + p[:, 1], A[:, 5]]).astype(np.float32); nb = ['p0', 'p1', 'pd', 'ps', 'lage']; XP = np.column_stack([B, A[:, 6:10]]).astype(np.float32); npm = nb + ['lpm', 'lpm5', 'lpm20', 'dlpm5']
par = dict(objective='regression', learning_rate=.03, num_leaves=8, min_data_in_leaf=8000, feature_fraction=.9, bagging_fraction=.6, bagging_freq=1, lambda_l2=100.0, num_threads=24, verbose=-1, extra_trees=True)
def fit(Xm, nm, rounds=(60, 150, 300)):
    o = {r: np.zeros_like(p) for r in rounds}
    for f in range(4):
        tr = fo != f; te = ~tr
        for k in (0, 1):
            b = lgb.train(par, lgb.Dataset(Xm[tr], label=y[tr, k], weight=np.abs(y[tr, k]) + 1e-3, init_score=p[tr, k], feature_name=nm), num_boost_round=max(rounds))
            for r in rounds: o[r][te, k] = np.clip(p[te, k] + b.predict(Xm[te], num_iteration=r), -2, 2)
    return o
def mom(pp):      # per-sequence sufficient statistics for the weighted Pearson of each target
    out = np.zeros((len(us), 2, 6))
    for k in (0, 1):
        w = np.abs(y[:, k]); cols = [w, w * y[:, k], w * pp[:, k], w * y[:, k] ** 2, w * pp[:, k] ** 2, w * y[:, k] * pp[:, k]]
        for j, c in enumerate(cols): out[:, k, j] = np.bincount(si, weights=c, minlength=len(us))
    return out
def sc(Mm):
    r = []
    for k in (0, 1):
        s, sy, sp, syy, spp, syp = Mm[:, k].sum(0); cov = syp / s - sy * sp / s ** 2; vy = syy / s - (sy / s) ** 2; vp_ = spp / s - (sp / s) ** 2; r.append(cov / np.sqrt(vy * vp_))
    return float(np.mean(r))
M0 = mom(p); oc = fit(B, nb); op = fit(XP, npm); r2 = np.random.RandomState(2)
print(f'r{REG} {HALF}: scored rows {len(seq)}, {len(us)} sequences; base (cross-fit teacher CTF) {sc(M0):.4f}', flush=True)
for r in oc:
    Mc = mom(oc[r]); Mp = mom(op[r]); dpc = []; dp0 = []; dc0 = []
    for _ in range(400):
        i = r2.randint(0, len(us), len(us)); a0 = sc(M0[i]); ac = sc(Mc[i]); ap_ = sc(Mp[i]); dpc.append(ap_ - ac); dp0.append(ap_ - a0); dc0.append(ac - a0)
    print(f'   {r:3d} rounds: ctrl {sc(Mc):.4f} ({np.mean(dc0):+.4f}+-{np.std(dc0):.4f})   +pm {sc(Mp):.4f} ({np.mean(dp0):+.4f}+-{np.std(dp0):.4f})   +pm over ctrl {np.mean(dpc):+.4f}+-{np.std(dpc):.4f}', flush=True)
