"""r0 honest V2, row level: the package's own age-gated mix rule (solution.py _SideEng.step, qmix = w0, w300, w1000, t0) between the minGRU pair and ONE WorldLOB student."""
import numpy as np, sys, os
sys.path.insert(0, "/workspace/cx"); os.chdir("/workspace/cx")
from fbm import *
A = "/workspace/cx/audit_r0/"
IDX = np.load(A + "IDX_STQU_s96.npy"); v2 = np.isin(IDX[:, 0], V2); seq = IDX[v2, 0]; row = IDX[v2, 1]; AG = age_all(); Y = np.load(D + "valid_y.npy", mmap_mode="r")
names = ["STQU_s96", "STQU_s197", "STW5T_s96_amp", "STW4T_s96", "STW2C_s96", "STW3T_s96", "CT4F", "TQU"]
P = {n: np.zeros((len(seq), 2)) for n in names}; y = np.zeros((len(seq), 2)); age = np.zeros(len(seq))
mm = {n: np.load(PRED + n + ".npy", mmap_mode="r") for n in names}
for s in np.unique(seq):
    i = seq == s; r = row[i]; y[i] = np.asarray(Y[s])[r]; age[i] = np.asarray(AG[s])[r]
    for n in names: P[n][i] = np.asarray(mm[n][s])[r].astype(np.float64)
y = np.clip(y, -2, 2); us = np.unique(seq); si = np.searchsorted(us, seq)
def suff(q):
    q = np.clip(q, -2, 2); r = []
    for k in (0, 1):
        y_ = y[:, k]; p_ = q[:, k]; w_ = np.abs(y_); r.append(np.stack([np.bincount(si, weights=v, minlength=len(us)) for v in (w_, w_ * y_, w_ * p_, w_ * y_ * y_, w_ * p_ * p_, w_ * y_ * p_)], 1))
    return r
def cor(S, ii=None):
    o = []
    for s in S:
        t = (s if ii is None else s[ii]).sum(0); my = t[1] / t[0]; mp = t[2] / t[0]; o.append((t[5] / t[0] - my * mp) / np.sqrt((t[3] / t[0] - my * my) * (t[4] / t[0] - mp * mp)))
    return float(np.mean(o))
rng = np.random.RandomState(0); BI = [rng.randint(0, len(us), len(us)) for _ in range(300)]
def boot(Sa, Sb): return float(np.std([cor(Sa, ii) - cor(Sb, ii) for ii in BI]))
def gate(w0, w300, w1000, t0):
    m = np.where(age <= t0, w0, np.where(age < 300, w0 + (w300 - w0) * (age - t0) / max(300.0 - t0, 1.0), np.where(age < 1000, w300 + (w1000 - w300) * (age - 300.0) / 700.0, w1000)))
    return m[:, None]
for pw in ((0.5, 0.5), (0.65, 0.35)):
    pair = pw[0] * P["STQU_s96"] + pw[1] * P["STQU_s197"]; S0 = suff(pair)
    print("\nminGRU pair weights %s: r0 V2 %.5f   (teacher TQU %.5f, CT4F %.5f)" % (pw, cor(S0), cor(suff(P["TQU"])), cor(suff(P["CT4F"]))))
    for wl in ("STW5T_s96_amp", "STW4T_s96", "STW2C_s96"):
        print("  with %s (qmix rule of solution.py: share w0 up to age t0, linear to 0 at 300 rows):" % wl)
        for t0 in (20, 50, 100, 200):
            line = "    t0=%3d: " % t0
            for w0 in (0.3, 0.5, 0.7):
                Sg = suff((1 - gate(w0, 0, 0, t0)) * pair + gate(w0, 0, 0, t0) * P[wl]); line += " w0=%.1f %+.5f (sd %.5f) |" % (w0, cor(Sg) - cor(S0), boot(Sg, S0))
            print(line)
        Sg = suff(0.65 * pair + 0.35 * P[wl]); print("    ungated share .35: %+.5f (sd %.5f)   ungated .2: %+.5f" % (cor(Sg) - cor(S0), boot(Sg, S0), cor(suff(0.8 * pair + 0.2 * P[wl])) - cor(S0)))
# two WL students in the fresh cells
pair = 0.5 * P["STQU_s96"] + 0.5 * P["STQU_s197"]; S0 = suff(pair); g = gate(1.0, 0, 0, 100)
for nm, q in (("WL5 .5", 0.5 * P["STW5T_s96_amp"]), ("WL5 .3 + WL2C .2", 0.3 * P["STW5T_s96_amp"] + 0.2 * P["STW2C_s96"]), ("WL5 .3 + WL4 .2", 0.3 * P["STW5T_s96_amp"] + 0.2 * P["STW4T_s96"])):
    sh = 0.5; Sg = suff((1 - sh * g) * pair + g * q); print("fresh cells (t0 100): pair .5 + %-18s %+.5f (sd %.5f)" % (nm, cor(Sg) - cor(S0), boot(Sg, S0)))
# by half of the sequences (stability)
h = rng.permutation(len(us)); Sg = suff((1 - gate(0.5, 0, 0, 100)) * pair + gate(0.5, 0, 0, 100) * P["STW5T_s96_amp"])
print("stability (w0 .5, t0 100, WL5): half A %+.5f  half B %+.5f ; share of sequences with a positive delta: %.2f" % (cor(Sg, h[:99]) - cor(S0, h[:99]), cor(Sg, h[99:]) - cor(S0, h[99:]), np.mean([cor(Sg, [j]) > cor(S0, [j]) for j in range(len(us)) if S0[0][j, 0] > 50])))
