"""On SCORED rows of V1 (belief = cross-fit teacher CTF, honest there): does the CAUSAL mask probability pm (mask model fitted on V2, honest on V1) carry label information beyond the belief?
usage: sel2.py REG"""
import numpy as np, lightgbm as lgb, sys
from sklearn.metrics import roc_auc_score
D = '/workspace/cx/data/'; L, WARM = 20000, 99; REG = int(sys.argv[1])
UN = np.array([.125, .241, .469, .657]); U = np.load(D + 'valid_unit.npy'); RV = np.argmin(np.abs(U[:, None] - UN[None]), 1)
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V1 = np.sort(vp[:936]); seqs = [s for s in V1 if RV[s] == REG]
X = np.load(D + 'valid_x.npy', mmap_mode='r'); Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); PM = np.load(D + 'valid_pm_fromv2.npy', mmap_mode='r'); P = np.load('/dev/shm/tch/valid_tchCTF.npy', mmap_mode='r')
rows = []; pos = np.arange(L)
for s in seqs:
    a6 = np.asarray(X[s][:, 110]).astype(np.float32) < -5; last = np.maximum.accumulate(np.where(a6, pos, -1)); age = np.where(last >= 0, pos - last, 9999)
    m = np.asarray(M[s]).copy(); m[:WARM] = False; i = np.flatnonzero(m)
    if len(i) == 0: continue
    pm = np.asarray(PM[s]).astype(np.float32).reshape(L, -1)[:, 0]; lp = np.log(np.clip(pm, 1e-4, 1))
    # causal summaries of the mask probability: now, mean over the last 5 / 20 rows, change vs 5 rows ago
    c = np.concatenate([[0], np.cumsum(lp)]); m5 = (c[i + 1] - c[np.maximum(i - 4, 0)]) / np.minimum(i + 1, 5); m20 = (c[i + 1] - c[np.maximum(i - 19, 0)]) / np.minimum(i + 1, 20)
    rows.append(np.column_stack([np.full(len(i), s), np.asarray(Y[s])[i].astype(np.float32), np.asarray(P[s])[i].astype(np.float32), np.log1p(age[i]), lp[i], m5, m20, lp[i] - lp[np.maximum(i - 5, 0)]]))
A = np.concatenate(rows); seq = A[:, 0].astype(int); y = np.clip(A[:, 1:3], -2, 2); p = A[:, 3:5]; us = np.unique(seq); si = np.searchsorted(us, seq); fo = (np.random.RandomState(1).permutation(len(us)) % 4)[si]
B = np.column_stack([p, p[:, 0] - p[:, 1], p[:, 0] + p[:, 1], A[:, 5]]); nb = ['p0', 'p1', 'pd', 'ps', 'lage']; PMF = A[:, 6:10]; npm = ['lpm', 'lpm5', 'lpm20', 'dlpm5']
par = dict(objective='binary', learning_rate=.03, num_leaves=15, min_data_in_leaf=5000, feature_fraction=.9, bagging_fraction=.6, bagging_freq=1, lambda_l2=50.0, num_threads=24, verbose=-1)
dd = y[:, 0] - y[:, 1]; print(f'r{REG}: scored rows {len(seq)} in {len(us)} V1 sequences; mean pm on scored rows {np.exp(A[:, 6]).mean():.3f}', flush=True)
for tn, t, ok in (('direction', (dd > 0).astype(float), dd != 0), ('run', (y.max(1) > 1e-6).astype(float), np.ones(len(dd), bool))):
    res = {}
    for tag, Xm, nm in (('belief', B, nb), ('+pm', np.column_stack([B, PMF]), nb + npm)):
        o = np.zeros(len(t)); imp = np.zeros(len(nm))
        for f in range(4):
            tr = (fo != f) & ok; b = lgb.train(par, lgb.Dataset(Xm[tr].astype(np.float32), label=t[tr], feature_name=nm), num_boost_round=250); o[fo == f] = b.predict(Xm[fo == f].astype(np.float32)); imp += b.feature_importance('gain')
        res[tag] = -(t * np.log(np.clip(o, 1e-6, 1)) + (1 - t) * np.log(np.clip(1 - o, 1e-6, 1))); auc = roc_auc_score(t[ok], o[ok])
        print(f'   {tn:9s} {tag:7s}: logloss {res[tag][ok].mean():.5f} AUC {auc:.4f}  top: ' + ', '.join(f'{nm[i]} {imp[i] / imp.sum():.2f}' for i in np.argsort(-imp)[:6]), flush=True)
    d_ = np.bincount(si, weights=(res['+pm'] - res['belief']) * ok, minlength=len(us)); c_ = np.bincount(si, weights=ok.astype(float), minlength=len(us)); r2 = np.random.RandomState(2); v = []
    for _ in range(400): i = r2.randint(0, len(us), len(us)); v.append(d_[i].sum() / c_[i].sum())
    print(f'   {tn}: logloss change from the causal mask probability: {np.mean(v):+.5f} +- {np.std(v):.5f}  (negative = information)', flush=True)
