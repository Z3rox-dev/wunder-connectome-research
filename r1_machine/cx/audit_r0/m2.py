import numpy as np, sys
sys.path.insert(0, "/workspace/cx")
from fbm import *
np.set_printoptions(linewidth=250, precision=3, suppress=True)
r0 = np.flatnonzero(RV == 0); Y = np.load(D + "valid_y.npy", mmap_mode="r"); M = np.load(D + "valid_m.npy", mmap_mode="r")
def wc(y, p):
    y = np.clip(y.astype(np.float64), -2, 2); p = np.clip(p.astype(np.float64), -2, 2); w = np.abs(y); my = (w * y).sum() / w.sum(); mp = (w * p).sum() / w.sum()
    return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum())
for n in ("STQU_s96", "STQU_s197"):
    P = np.load(f"P_{n}.npy", mmap_mode="r"); R = np.load(PRED + n + ".npy", mmap_mode="r")
    v2m = np.isin(r0, V2); ys = []; ps = []; rs = []
    for j in np.flatnonzero(v2m):
        s = r0[j]; m = np.asarray(M[s]).copy(); m[:WARM] = False; ys.append(np.asarray(Y[s])[m]); ps.append(np.asarray(P[j])[m].astype(np.float32)); rs.append(np.asarray(R[s])[m].astype(np.float32))
    y = np.concatenate(ys); p = np.concatenate(ps); r = np.concatenate(rs)
    print(n, "V2 r0: my CPU fp32 path", [round(wc(y[:, k], p[:, k]), 5) for k in (0, 1)], np.mean([wc(y[:, k], p[:, k]) for k in (0, 1)]).round(5), " stored (GPU bf16)", np.mean([wc(y[:, k], r[:, k]) for k in (0, 1)]).round(5), " corr(cpu, stored)", np.corrcoef(p.ravel(), r.ravel())[0, 1].round(6), "max abs diff", np.abs(p - r).max().round(3))
    z = np.load(f"sat_{n}.npz"); nz, sat, xsat, nrow = z["nz"], z["sat"], z["xsat"], float(z["nrow"]); ds = z["dscale"]
    grp = [("i0 bid px", 0, 11), ("i0 ask px", 11, 22), ("i0 bid vol", 22, 33), ("i0 ask vol", 33, 44), ("i0 tr px", 44, 48), ("i0 tr vol", 48, 52), ("i1 bid px", 52, 63), ("i1 ask px", 63, 74), ("i1 bid vol", 74, 85), ("i1 ask vol", 85, 96), ("i1 tr px", 96, 100), ("i1 tr vol", 100, 104), ("extras", 104, 112)]
    print("  diff channel d=(x_t-x_{t-1})*dscale clamp 5:  group | P(d!=0) | P(|d|>=5 | d!=0) | P(raw |x|>=5.19) | dscale range")
    for g, a, b in grp:
        print(f"   {g:11s} {nz[a:b].sum() / nrow / (b - a):7.4f} {sat[a:b].sum() / max(nz[a:b].sum(), 1):7.4f} {xsat[a:b].sum() / nrow / (b - a):9.5f}   {ds[a:b].min():7.2f} .. {ds[a:b].max():7.2f}")
    print("   per column sat|changed, i0 px:", (sat[:22] / np.maximum(nz[:22], 1)).round(2)); print("   per column sat|changed, i1 px:", (sat[52:74] / np.maximum(nz[52:74], 1)).round(2)); print("   per column sat|changed, extras:", (sat[104:] / np.maximum(nz[104:], 1)).round(2), " P(d!=0)", (nz[104:] / nrow).round(3))
    us = z["um_sat"].reshape(4, 44); un = z["um_nz"].reshape(4, 44)
    for b_, g in enumerate(("i0 bid", "i0 ask", "i1 bid", "i1 ask")):
        print(f"   unmixQ {g}: level |asinh|>=8 per source {(us[b_, :11] / nrow).round(4)}  increment |asinh|>=6 | nonzero {(us[b_, 11:22] / np.maximum(un[b_, 11:22], 1)).round(4)}  P(incr!=0) {(un[b_, 11:22] / nrow).round(3)}  P(onehot!=0) {(un[b_, 22:33] / nrow).round(3)}")
    break
