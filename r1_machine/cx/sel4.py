"""Joint non-linear recalibration of the two outputs: regularised GBM corrector y_k ~ init p_k + f(p0, p1 [, age]) on SCORED rows, 4-fold by sequence inside one half of valid.
Honest students (never exposed to V2) on V2.   usage: sel4.py REG PRED.npy [v1|v2]"""
import numpy as np, lightgbm as lgb, sys, os
D = '/workspace/cx/data/'; L, WARM = 20000, 99; REG = int(sys.argv[1]); HALF = sys.argv[3] if len(sys.argv) > 3 else 'v2'
UN = np.array([.125, .241, .469, .657]); U = np.load(D + 'valid_unit.npy'); RV = np.argmin(np.abs(U[:, None] - UN[None]), 1)
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V1 = np.sort(vp[:936]); V2 = np.sort(vp[936:]); seqs = [s for s in (V1 if HALF == 'v1' else V2) if RV[s] == REG]
X = np.load(D + 'valid_x.npy', mmap_mode='r'); Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); P = np.load(sys.argv[2], mmap_mode='r')
rows = []; pos = np.arange(L)
for s in seqs:
    a6 = np.asarray(X[s][:, 110]).astype(np.float32) < -5; last = np.maximum.accumulate(np.where(a6, pos, -1)); age = np.where(last >= 0, pos - last, 9999)
    m = np.asarray(M[s]).copy(); m[:WARM] = False; i = np.flatnonzero(m)
    if len(i): rows.append(np.column_stack([np.full(len(i), s), np.asarray(Y[s])[i].astype(np.float32), np.asarray(P[s])[i].astype(np.float32), np.log1p(age[i])]))
A = np.concatenate(rows); seq = A[:, 0].astype(int); y = np.clip(A[:, 1:3].astype(np.float64), -2, 2); p = np.clip(A[:, 3:5].astype(np.float64), -2, 2); us = np.unique(seq); si = np.searchsorted(us, seq); fo = (np.random.RandomState(1).permutation(len(us)) % 4)[si]
F2 = np.column_stack([p, p[:, 0] - p[:, 1], p[:, 0] + p[:, 1]]).astype(np.float32); F3 = np.column_stack([F2, A[:, 5]]).astype(np.float32)
par = dict(objective='regression', learning_rate=.03, num_leaves=8, min_data_in_leaf=8000, feature_fraction=.9, bagging_fraction=.6, bagging_freq=1, lambda_l2=100.0, num_threads=24, verbose=-1, extra_trees=True)
def fit(Xm, nm, rounds=(60, 150, 300)):
    o = {r: np.zeros_like(p) for r in rounds}
    for f in range(4):
        tr = fo != f; te = ~tr
        for k in (0, 1):
            b = lgb.train(par, lgb.Dataset(Xm[tr], label=y[tr, k], weight=np.abs(y[tr, k]) + 1e-3, init_score=p[tr, k], feature_name=nm), num_boost_round=max(rounds))
            for r in rounds: o[r][te, k] = np.clip(p[te, k] + b.predict(Xm[te], num_iteration=r), -2, 2)
    return o
def own(rounds=150):      # each target recalibrated from its OWN output only (1-D): separates 'calibration' from 'cross information'
    o = np.zeros_like(p)
    for f in range(4):
        tr = fo != f; te = ~tr
        for k in (0, 1):
            b = lgb.train(par, lgb.Dataset(F2[tr][:, k:k + 1], label=y[tr, k], weight=np.abs(y[tr, k]) + 1e-3, init_score=p[tr, k]), num_boost_round=rounds); o[te, k] = np.clip(p[te, k] + b.predict(F2[te][:, k:k + 1]), -2, 2)
    return o
def mom(pp):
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
M0 = mom(p); r2 = np.random.RandomState(2)
def rep(tag, pp):
    Mx = mom(pp); d = []
    for _ in range(400): i = r2.randint(0, len(us), len(us)); d.append(sc(Mx[i]) - sc(M0[i]))
    print(f'   {tag:34s} {sc(Mx):.4f}  ({np.mean(d):+.4f} +- {np.std(d):.4f})', flush=True)
print(f'r{REG} {HALF} {os.path.basename(sys.argv[2])}: scored rows {len(seq)}, {len(us)} sequences; base {sc(M0):.4f}', flush=True)
rep('own output only (1-D), 150 rounds', own())
o2 = fit(F2, ['p0', 'p1', 'pd', 'ps']); o3 = fit(F3, ['p0', 'p1', 'pd', 'ps', 'lage'])
for r in o2: rep(f'joint (p0, p1), {r} rounds', o2[r])
for r in o3: rep(f'joint (p0, p1) + age, {r} rounds', o3[r])
