"""Global V2 score of the honest package (HON5s layout) with r0 replaced by the age-gated run; paired bootstrap over sequences (test of 1970 sequences)."""
import numpy as np, sys, os
sys.path.insert(0, "/workspace/cx"); os.chdir("/workspace/cx")
from fbm import *
A = "/workspace/cx/audit_r0/"; Y = np.load(D + "valid_y.npy", mmap_mode="r"); M = np.load(D + "valid_m.npy", mmap_mode="r"); REF = np.load(PRED + "HON5s_k.npy", mmap_mode="r")
ids0 = np.intersect1d(np.flatnonzero(RV == 0), V2); tags = sys.argv[1:]; Q = {t: np.load(A + "Q_%s.npy" % t, mmap_mode="r") for t in tags}
S = {t: np.zeros((len(V2), 2, 6)) for t in ["ref"] + tags}
for j, s in enumerate(V2):
    m = np.asarray(M[s]).copy(); m[:WARM] = False
    if not m.any(): continue
    y = np.clip(np.asarray(Y[s])[m].astype(np.float64), -2, 2); base = np.clip(np.asarray(REF[s])[m].astype(np.float64), -2, 2)
    for t in ["ref"] + tags:
        p = base
        if t != "ref" and RV[s] == 0: p = np.clip(np.asarray(Q[t][np.searchsorted(ids0, s)])[m].astype(np.float64), -2, 2)
        for k in (0, 1):
            w = np.abs(y[:, k]); S[t][j, k] = [w.sum(), (w * y[:, k]).sum(), (w * p[:, k]).sum(), (w * y[:, k] ** 2).sum(), (w * p[:, k] ** 2).sum(), (w * y[:, k] * p[:, k]).sum()]
def cor(s, ii=None):
    o = []
    for k in (0, 1):
        t = (s[:, k] if ii is None else s[ii, k]).sum(0); my = t[1] / t[0]; mp = t[2] / t[0]; o.append((t[5] / t[0] - my * mp) / np.sqrt((t[3] / t[0] - my * my) * (t[4] / t[0] - mp * mp)))
    return float(np.mean(o))
rng = np.random.RandomState(0); BI = [rng.randint(0, len(V2), 1970) for _ in range(400)]
print("global V2, honest package HON5s (kernel): %.5f   r0 share of sequences in V2: %.3f" % (cor(S["ref"]), np.mean(RV[V2] == 0)))
for t in tags: print("  r0 from run %-6s: global %.5f  delta %+.5f  (paired bootstrap sd for a 1970-sequence test: %.5f)" % (t, cor(S[t]), cor(S[t]) - cor(S["ref"]), float(np.std([cor(S[t], ii) - cor(S["ref"], ii) for ii in BI]))))
