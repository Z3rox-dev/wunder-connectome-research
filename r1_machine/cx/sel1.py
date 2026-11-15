"""Is the scoring mask informative about the label beyond what a causal model knows?   (selection-conditional expectation vs plain conditional expectation)
All rows >= 99 of V1 sequences of one regime (honest there: belief = cross-fit teacher CTF, pm = causal mask model fitted on V2), binary targets direction / run.
Feature sets: belief + age + pm  vs  + is_scored.  4-fold by sequence, bootstrap by sequence.   usage: sel1.py REG [frac]"""
import numpy as np, lightgbm as lgb, sys, os, time
from sklearn.metrics import roc_auc_score
D = '/workspace/cx/data/'; L, WARM = 20000, 99; REG = int(sys.argv[1]); FRAC = float(sys.argv[2]) if len(sys.argv) > 2 else .25
UN = np.array([.125, .241, .469, .657]); U = np.load(D + 'valid_unit.npy'); RV = np.argmin(np.abs(U[:, None] - UN[None]), 1)
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V1 = np.sort(vp[:936]); seqs = [s for s in V1 if RV[s] == REG]
X = np.load(D + 'valid_x.npy', mmap_mode='r'); Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); PM = np.load(D + 'valid_pm_fromv2.npy', mmap_mode='r'); P = np.load('/dev/shm/tch/valid_tchCTF.npy', mmap_mode='r')
rs = np.random.RandomState(5); rows = []; pos = np.arange(L)
for s in seqs:
    a6 = np.asarray(X[s][:, 110]).astype(np.float32) < -5; last = np.maximum.accumulate(np.where(a6, pos, -1)); age = np.where(last >= 0, pos - last, 9999)
    m = np.asarray(M[s]); keep = (pos >= WARM) & ((rs.rand(L) < FRAC) | m)          # all scored rows + a random fraction of the others
    i = np.flatnonzero(keep); y = np.asarray(Y[s])[i].astype(np.float32); p = np.asarray(P[s])[i].astype(np.float32); pm = np.asarray(PM[s])[i].astype(np.float32).reshape(len(i), -1)[:, 0]
    w = np.where(m[i], 1.0, 1.0 / FRAC)                                                # undo the over-sampling of scored rows
    rows.append(np.column_stack([np.full(len(i), s), i, y, p, pm, np.log1p(age[i]), m[i], w]))
A = np.concatenate(rows); seq = A[:, 0].astype(int); y = np.clip(A[:, 2:4], -2, 2); p = A[:, 4:6]; pm = A[:, 6]; lage = A[:, 7]; sc = A[:, 8]; w = A[:, 9]
us = np.unique(seq); si = np.searchsorted(us, seq); fo = (np.random.RandomState(1).permutation(len(us)) % 4)[si]
print(f'r{REG}: {len(us)} V1 sequences, rows {len(seq)} ({int(sc.sum())} scored); AUC of pm for the mask (weighted) {roc_auc_score(sc, pm, sample_weight=w):.4f}', flush=True)
B = np.column_stack([p, p[:, 0] - p[:, 1], p[:, 0] + p[:, 1], lage, pm]); nb = ['p0', 'p1', 'pd', 'ps', 'lage', 'pm']
par = dict(objective='binary', learning_rate=.05, num_leaves=31, min_data_in_leaf=3000, feature_fraction=.9, bagging_fraction=.6, bagging_freq=1, lambda_l2=20.0, num_threads=24, verbose=-1)
dd = y[:, 0] - y[:, 1]
for tn, t, ok in (('direction', (dd > 0).astype(float), dd != 0), ('run', (y.max(1) > 1e-6).astype(float), np.ones(len(dd), bool))):
    res = {}
    for tag, Xm, nm in (('causal', B, nb), ('+is_scored', np.column_stack([B, sc]), nb + ['scored'])):
        o = np.zeros(len(t))
        for f in range(4):
            tr = (fo != f) & ok; b = lgb.train(par, lgb.Dataset(Xm[tr].astype(np.float32), label=t[tr], weight=w[tr], feature_name=nm), num_boost_round=200); o[fo == f] = b.predict(Xm[fo == f].astype(np.float32))
        res[tag] = -(t * np.log(np.clip(o, 1e-6, 1)) + (1 - t) * np.log(np.clip(1 - o, 1e-6, 1)))
    def boot(sub):
        m_ = ok & sub; d_ = np.bincount(si, weights=(res['+is_scored'] - res['causal']) * w * m_, minlength=len(us)); c_ = np.bincount(si, weights=w * m_, minlength=len(us)); r2 = np.random.RandomState(2); v = []
        for _ in range(300): i = r2.randint(0, len(us), len(us)); v.append(d_[i].sum() / c_[i].sum())
        return np.mean(v), np.std(v)
    print(f'--- {tn}: logloss causal on scored rows {np.average(res["causal"][ok & (sc > 0)]):.5f}, on unscored rows {np.average(res["causal"][ok & (sc == 0)], weights=w[ok & (sc == 0)]):.5f}; change when the model may see the mask bit (negative = the mask carries label information): all rows {boot(np.ones(len(t), bool))[0]:+.5f}+-{boot(np.ones(len(t), bool))[1]:.5f}   SCORED rows {boot(sc > 0)[0]:+.5f}+-{boot(sc > 0)[1]:.5f}   unscored rows {boot(sc == 0)[0]:+.5f}+-{boot(sc == 0)[1]:.5f}', flush=True)
    # conditional base rates: does the label distribution differ between scored and unscored rows at equal belief?
    q = np.digitize(p[:, 0] - p[:, 1], np.quantile((p[:, 0] - p[:, 1])[sc > 0], [.1, .3, .5, .7, .9]))
    print('    P(target) by belief bin, scored vs unscored: ' + '  '.join(f'{np.average(t[ok & (q == b) & (sc > 0)]):.3f}/{np.average(t[ok & (q == b) & (sc == 0)], weights=w[ok & (q == b) & (sc == 0)]):.3f}' for b in range(6)), flush=True)
