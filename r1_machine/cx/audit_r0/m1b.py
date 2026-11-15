import numpy as np, sys
sys.path.insert(0, "/workspace/cx")
from fbm import *
np.set_printoptions(linewidth=250, precision=5, suppress=True)
Y = np.load(D + "valid_y.npy", mmap_mode="r"); M = np.load(D + "valid_m.npy", mmap_mode="r")
vu = np.load(D + "valid_unit.npy"); r0 = np.flatnonzero(RV == 0)
print("valid_unit r0: min max uniq", vu[r0].min(), vu[r0].max(), np.unique(vu[r0].round(5))[:10], "dtype y", Y.dtype)
tu = np.load(D + "train_unit.npy"); print("train regime counts", np.bincount(np.argmin(np.abs(tu[:, None] - UN[None]), 1)), "share", np.bincount(np.argmin(np.abs(tu[:, None] - UN[None]), 1)) / len(tu))
fr = []; big = []
for s in r0[:60]:
    y = np.asarray(Y[s]).astype(np.float64); m = np.asarray(M[s]).copy(); m[:WARM] = False
    yy = y[m]; u = yy / vu[s]; f = np.abs(u - np.rint(u)); fr.append(f[np.abs(yy) <= 2.0].ravel()); big.append(f[np.abs(yy) > 2.0].ravel())
fr = np.concatenate(fr); big = np.concatenate(big)
print("|y|<=2: frac-part quantiles", np.quantile(fr, [.5, .9, .99, .999, 1.0]), " share > .02:", np.mean(fr > .02))
print("|y|>2 : frac-part quantiles", np.quantile(big, [.5, .9, .99, 1.0]))
# fp16 storage spacing near 2: 2^-9 = .002 -> /0.125 = .016
s = r0[0]; y = np.asarray(Y[s]).astype(np.float64); print("sample labels", y[5000:5012].T, "unit", vu[s])
