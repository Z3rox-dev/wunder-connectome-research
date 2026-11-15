import numpy as np, sys
sys.path.insert(0, "/workspace/cx")
from fbm import *
np.set_printoptions(linewidth=250, precision=4, suppress=True)
Y = np.load(D + "valid_y.npy", mmap_mode="r"); M = np.load(D + "valid_m.npy", mmap_mode="r")
S = np.load(PRED + "STQU_s96.npy", mmap_mode="r"); T = np.load(PRED + "TQU.npy", mmap_mode="r")
tu = np.load(D + "train_unit.npy"); TR = np.argmin(np.abs(tu[:, None] - UN[None]), 1); trsh = np.bincount(TR) / len(TR)
KDREG = np.array([.5, .5, .5, 2.0]); res = {}
for r in range(4):
    seqs = np.intersect1d(np.flatnonzero(RV == r), V2)[:120]
    a = dict(n=0, wk=0.0, se=0.0, vt=0.0, vy=0.0, nsc=0, se_sc=0.0, vt_sc=0.0, ay=0.0, lab=0.0, labw=0.0, sy2=0.0)
    for s in seqs:
        y = np.clip(np.asarray(Y[s]).astype(np.float64), -2, 2)[WARM:]; m = np.asarray(M[s])[WARM:]; p = np.clip(np.asarray(S[s]).astype(np.float64), -2, 2)[WARM:]; t = np.clip(np.asarray(T[s]).astype(np.float64), -2, 2)[WARM:]
        wk = (0.1 + m)[:, None]
        a["n"] += len(y); a["wk"] += wk.sum() * 2; a["se"] += (wk * (p - t) ** 2).sum(); a["vt"] += (wk * t ** 2).sum()
        a["nsc"] += m.sum() * 2; a["se_sc"] += ((p - t)[m] ** 2).sum(); a["vt_sc"] += (t[m] ** 2).sum(); a["ay"] += np.abs(y[m]).sum(); a["sy2"] += (y[m] ** 2).sum()
        w = np.abs(y) * wk; a["lab"] += (w * (p - y) ** 2).sum(); a["labw"] += w.sum()
    res[r] = a
    print("r%d: scored share %.3f  mean|y| scored %.3f  rms y scored %.3f  rms teacher (scored) %.3f  rms(student-teacher) scored %.4f -> relative %.3f   KD term per row mean(wk*(s-t)^2) %.5f   label wMSE %.4f" % (
        r, a["nsc"] / 2 / a["n"], a["ay"] / a["nsc"], np.sqrt(a["sy2"] / a["nsc"]), np.sqrt(a["vt_sc"] / a["nsc"]), np.sqrt(a["se_sc"] / a["nsc"]), np.sqrt(a["se_sc"] / a["vt_sc"]), a["se"] / (2 * a["n"]), a["lab"] / a["labw"]))
kd_row = np.array([res[r]["se"] / (2 * res[r]["n"]) for r in range(4)])
pool = trsh * 10207 + (np.bincount(RV) / len(RV)) * 3 * 1873; pool = pool / pool.sum()
print("pool share by regime (train fit + 3x valid)", pool)
sh = pool * KDREG * kd_row
print("KD loss share by regime with kdreg .5,.5,.5,2:", sh / sh.sum(), "  per-row KD residual r0/r3: %.3f" % (kd_row[0] / kd_row[3]), " agy claim (.125/.657)^2 = %.3f" % ((0.125 / 0.657) ** 2))
sh = pool * kd_row
print("KD loss share by regime with kdreg 1,1,1,1:", sh / sh.sum())
