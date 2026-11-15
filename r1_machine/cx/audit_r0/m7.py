"""r0, V2 scored rows, honest minGRU pair (STQU s96+s197) as base: regularised GBM corrector in SCORE units (as sel3/sel4), 4-fold by sequence.
Does a group of exactly decoded quantities add to the pair's prediction?   base = recalibration on (p0, p1, p0-p1, p0+p1)."""
import numpy as np, lightgbm as lgb, sys, os, time
sys.path.insert(0, "/workspace/cx"); os.chdir("/workspace/cx")
from fbm import *
A = "/workspace/cx/audit_r0/"
IDX = np.load(A + "IDX_STQU_s96.npy"); R = np.load(A + "rows_r0.npz"); PP = np.load(A + "pair_preds.npz"); AG = age_all()
v2 = np.isin(IDX[:, 0], V2); seq = IDX[v2, 0]; row = IDX[v2, 1]
y = np.clip(R["y"].astype(np.float64), -2, 2)[v2]; p = np.clip(PP["tr"].astype(np.float64), -2, 2)[v2]
mykey = IDX[v2, 0].astype(np.int64) * 20000 + IDX[v2, 1]
def table(f):
    d = np.load(f);
    if "seq" in d.files: key = d["seq"].astype(np.int64) * 20000 + d["row"]
    else: d0 = np.load("/dev/shm/lvl/r0.npz"); key = d0["seq"].astype(np.int64) * 20000 + d0["row"]
    o = np.argsort(key); al = o[np.searchsorted(key[o], mykey)]; assert (key[al] == mykey).all()
    return d["F"][al], [str(n) for n in d["names"]]
F0, N0 = table("/dev/shm/lvl/r0.npz"); FO, NO = table("/dev/shm/lvl/r0_ob.npz"); FL, NL = table("/dev/shm/lvl/r0_ld.npz")
age = np.zeros(len(seq));
for s in np.unique(seq):
    i = seq == s; age[i] = np.asarray(AG[s])[row[i]]
LG = np.load(A + "LG_STQU_s96.npy")[v2].reshape(-1, 2, 15).astype(np.float64); LG = LG - LG.max(-1, keepdims=True); PR = np.exp(LG); PR /= PR.sum(-1, keepdims=True); PR = PR.reshape(-1, 30).astype(np.float32)
B = np.column_stack([p, p[:, 0] - p[:, 1], p[:, 0] + p[:, 1]]).astype(np.float32)
def cols(names, F, N): return F[:, [N.index(n) for n in names]]
groups = {
    "age+exact spread (direct decode)": np.column_stack([np.log1p(age), np.clip(R["ex"][v2], 1, 8), R["lin"][v2]]).astype(np.float32),
    "best volumes + imbalance (lvb lva imb)": cols(["lvb", "lva", "imb"], F0, N0),
    "episode ep_* (since the last i0 quote change)": F0[:, [j for j, n in enumerate(N0) if n.startswith("ep_")]],
    "order composition ob_* (fp32 exact)": FO,
    "physical-time lead ld_* (fp32 exact)": FL,
    "own bin probabilities (30)": PR,
}
us = np.unique(seq); si = np.searchsorted(us, seq); fo = (np.random.RandomState(1).permutation(len(us)) % 4)[si]
par = dict(objective="regression", learning_rate=.03, num_leaves=8, min_data_in_leaf=4000, feature_fraction=.8, bagging_fraction=.6, bagging_freq=1, lambda_l2=100.0, num_threads=8, verbose=-1, extra_trees=True)
def fit(Xm, rounds=200):
    o = np.zeros_like(p)
    for f in range(4):
        tr = fo != f; te = ~tr
        for k in (0, 1):
            b = lgb.train(par, lgb.Dataset(Xm[tr], label=y[tr, k], weight=np.abs(y[tr, k]) + 1e-3, init_score=p[tr, k]), num_boost_round=rounds)
            o[te, k] = np.clip(p[te, k] + b.predict(Xm[te]), -2, 2)
    return o
def suff(q):
    r = []
    for k in (0, 1):
        y_ = y[:, k]; p_ = q[:, k]; w_ = np.abs(y_); r.append(np.stack([np.bincount(si, weights=v, minlength=len(us)) for v in (w_, w_ * y_, w_ * p_, w_ * y_ * y_, w_ * p_ * p_, w_ * y_ * p_)], 1))
    return r
def cor(S):
    o = []
    for s in S:
        t = s.sum(0); my = t[1] / t[0]; mp = t[2] / t[0]; o.append((t[5] / t[0] - my * mp) / np.sqrt((t[3] / t[0] - my * my) * (t[4] / t[0] - mp * mp)))
    return float(np.mean(o))
def boot(Sa, Sb, n=300):
    rng = np.random.RandomState(0); d = []
    for _ in range(n):
        ii = rng.randint(0, len(us), len(us)); d.append(cor([s[ii] for s in Sa]) - cor([s[ii] for s in Sb]))
    return float(np.std(d))
t0 = time.time(); S0 = suff(p); print("rows %d seqs %d  base pair %.5f" % (len(seq), len(us), cor(S0)), flush=True)
ob = fit(B); Sb = suff(ob); print("recalibration on (p0,p1,pd,ps) only: %.5f  (delta vs raw %+.5f +- %.5f)   [%.0fs]" % (cor(Sb), cor(Sb) - cor(S0), boot(Sb, S0), time.time() - t0), flush=True)
for nm, G in groups.items():
    og = fit(np.column_stack([B, G])); Sg = suff(og); print("+ %-48s %.5f  delta vs recalibration %+.5f +- %.5f   [%.0fs]" % (nm, cor(Sg), cor(Sg) - cor(Sb), boot(Sg, Sb), time.time() - t0), flush=True)
