"""Score the end-to-end kernel runs of the honest package on r0 V2: plain (minGRU pair) vs age-gated mix with the WorldLOB5 student."""
import numpy as np, sys, os
sys.path.insert(0, "/workspace/cx"); os.chdir("/workspace/cx")
from fbm import *
A = "/workspace/cx/audit_r0/"; ids = np.intersect1d(np.flatnonzero(RV == 0), V2); Y = np.load(D + "valid_y.npy", mmap_mode="r"); M = np.load(D + "valid_m.npy", mmap_mode="r"); AG = age_all()
runs = [a for a in sys.argv[1:]]; Q = {r: np.load(A + "Q_%s.npy" % r, mmap_mode="r") for r in runs}; REF = np.load(PRED + "HON5s_k.npy", mmap_mode="r")
ys = []; ag = []; sq = []; ps = {r: [] for r in runs}; rf = []
for j, s in enumerate(ids):
    m = np.asarray(M[s]).copy(); m[:WARM] = False; ys.append(np.clip(np.asarray(Y[s])[m].astype(np.float64), -2, 2)); ag.append(np.asarray(AG[s])[m]); sq.append(np.full(m.sum(), j)); rf.append(np.asarray(REF[s])[m].astype(np.float64))
    for r in runs: ps[r].append(np.asarray(Q[r][j])[m].astype(np.float64))
y = np.concatenate(ys); age = np.concatenate(ag); si = np.concatenate(sq); rf = np.concatenate(rf); ps = {r: np.concatenate(v) for r, v in ps.items()}
def suff(q, msk=None):
    q = np.clip(q, -2, 2); r = []
    for k in (0, 1):
        y_ = y[:, k]; p_ = q[:, k]; w_ = np.abs(y_) * (1.0 if msk is None else msk); r.append(np.stack([np.bincount(si, weights=v, minlength=len(ids)) for v in (w_, w_ * y_, w_ * p_, w_ * y_ * y_, w_ * p_ * p_, w_ * y_ * p_)], 1))
    return r
def cor(S, ii=None):
    o = []
    for s in S:
        t = (s if ii is None else s[ii]).sum(0); my = t[1] / t[0]; mp = t[2] / t[0]; o.append((t[5] / t[0] - my * mp) / np.sqrt((t[3] / t[0] - my * my) * (t[4] / t[0] - mp * mp)))
    return float(np.mean(o))
rng = np.random.RandomState(0); BI = [rng.randint(0, len(ids), len(ids)) for _ in range(400)]
print("reference HON5s_k (stored kernel run of the same package) r0 V2: %.5f ; my plain run vs reference: max abs diff %.4f" % (cor(suff(rf)), float(np.abs(ps[runs[0]] - rf).max())))
S0 = suff(ps[runs[0]]); cells = [(0, 20), (20, 100), (100, 300), (300, 1000), (1000, 1e9)]
for r in runs:
    Sr = suff(ps[r]); line = "run %-10s r0 V2 %.5f  delta vs plain %+.5f (boot sd %.5f) | cells " % (r, cor(Sr), cor(Sr) - cor(S0), float(np.std([cor(Sr, ii) - cor(S0, ii) for ii in BI])))
    for lo, hi in cells:
        mk = ((age >= lo) & (age < hi)).astype(float); line += " %.4f" % cor(suff(ps[r], mk))
    qw = np.select([age < 300, age < 1000], [1.0, 3.0], 5.0); line += " | quiet-weighted %.5f (plain %.5f)" % (cor(suff(ps[r], qw)), cor(suff(ps[runs[0]], qw)))
    print(line)
