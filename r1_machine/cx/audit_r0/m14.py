"""r0 honest V2: what else adds to the minGRU pair?  r0-specialist students, label members (train only), old-front-end students, and combinations with the gated WorldLOB partner."""
import numpy as np, sys, os
sys.path.insert(0, "/workspace/cx"); os.chdir("/workspace/cx")
from fbm import *
cand = ["STQU_s96", "STQU_s197", "STQU_s300", "STW5T_s96_amp", "STW4T_s96", "STQR0_s96", "STQR0K2_s96", "STQR0K4_s96", "STQR0W_s96", "STQR0L_s96", "STB_s96", "STB_s197", "STQ0_s96", "STQ0_s197", "QD_s300", "QD_s400", "QD_s500", "LQR0_s300", "LQR0L_s300", "CT4F", "TQU"]
names = [n for n in cand if os.path.exists(PRED + n + ".npy")]; K = len(names); ix = {n: i for i, n in enumerate(names)}; print("available:", names)
MOM = moments(names); ids = np.flatnonzero(sel(0, V2))
def score(W, seqs=ids, cw=None):
    tot = np.zeros((2, 3, 3))
    for cc in range(NC):
        Am = agg(MOM, seqs, [cc], cw); T = np.zeros((3, K + 2)); T[0, :K] = W[cc]; T[1, K] = 1; T[2, K + 1] = 1; tot += np.einsum("ai,kij,bj->kab", T, Am, T)
    return corr(tot, np.array([1.0]))
def mk(d):
    W = np.zeros((NC, K))
    for c in range(NC):
        for n, v in d[c].items(): W[c, ix[n]] = v
    return W
rng = np.random.RandomState(0); BI = [ids[rng.randint(0, len(ids), len(ids))] for _ in range(300)]
pair = {"STQU_s96": .5, "STQU_s197": .5}; W_pair = mk([pair] * 5); gat = [{"STQU_s96": .25, "STQU_s197": .25, "STW5T_s96_amp": .5}] * 2 + [pair] * 3; W_gat = mk(gat)
def show(nm, d, ref=W_pair, refn="pair"):
    W = mk(d); print("%-78s %.4f  QW %.4f   vs %s %+.4f (sd %.4f)" % (nm, score(W), score(W, cw=[1, 1, 1, 3, 5]), refn, score(W) - score(ref), float(np.std([score(W, ii) - score(ref, ii) for ii in BI]))))
show("pair", [pair] * 5); show("pair + WL5 gated (cells 0-100, share .5)", gat)
for n in names:
    if n in ("STQU_s96", "STQU_s197", "STW5T_s96_amp", "CT4F", "TQU"): continue
    show("single " + n, [{n: 1.0}] * 5)
    show("   pair + %s (1/3 each, all cells)" % n, [{"STQU_s96": 1 / 3, "STQU_s197": 1 / 3, n: 1 / 3}] * 5)
    show("   gated pair+WL5, + %s share .25 everywhere" % n, [{k: v * .75 for k, v in g.items()} | {n: .25} for g in gat], W_gat, "gated")
