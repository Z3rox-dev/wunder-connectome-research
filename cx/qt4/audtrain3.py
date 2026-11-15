"""Precision-aware audit on fp16 TRAIN vs fp16 VALID.  For each row and decoded coordinate a: bound_a = sum_c |M[c,a]| * du_c + .02, du_c = slope of the bin * 99 phi(z) * half fp16 step of z.
A row PASSES if every coordinate is within its bound of an integer; only rows where the test is informative (max bound < .3) are counted.  Prices also: distances strictly decreasing."""
import numpy as np, sys, torch
from scipy.special import ndtr
from scipy.stats import norm
KN = np.arange(100.0); NT = int(sys.argv[1]); NV = int(sys.argv[2])
v4 = torch.load('/workspace/cx/runs/qtd_v4.pt', weights_only=False); L = v4['L'].numpy(); AV = v4['A'].numpy(); C0 = v4['c0'].numpy()
QV = np.stack([np.concatenate([[0], np.cumsum(np.exp(L[r]))]) + C0[r] for r in range(4)])
px = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); QP = np.asarray(px['q']); AP = [np.asarray(px['A0']), np.asarray(px['A1'])]; NW = float(px['nw'])
dp = torch.load('/workspace/cx/runs/qdp.pt', weights_only=False); QD = np.asarray(dp['q']); QQ = np.asarray(dp['Q'])
def regimes(f): u = np.load(f); return np.argmin(np.abs(u[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
SETS = {'train': (np.load('/workspace/cx/data/train_x.npy', mmap_mode='r'), regimes('/workspace/cx/data/train_unit.npy'), NT), 'valid': (np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'), regimes('/workspace/cx/data/valid_unit.npy'), NV)}
def check(Z16, q, M, scale=1.0, decreasing=False):
    z = Z16.astype(np.float64); P = ndtr(z) * 99; k = np.clip(np.floor(P), 0, 98).astype(int); slope = (q[k + 1] - q[k]) / scale
    dz = 0.5 * np.spacing(np.abs(Z16)).astype(np.float64); du = np.abs(np.interp(ndtr(z + dz) * 99, KN, q) - np.interp(ndtr(z - dz) * 99, KN, q)) / 2 / scale
    x = (np.interp(P, KN, q) / scale) @ M; bnd = du @ np.abs(M) + .02; dev = np.abs(x - np.round(x)); info = bnd.max(1) < .3
    ok = (dev <= bnd).all(1)
    if decreasing: ok &= (np.diff(np.round(x)[:, 1:], axis=1) < 0).all(1)
    return ok, info
for nm, (X, rg, ns) in SETS.items():
    for r in range(4):
        idx = np.flatnonzero(rg == r); idx = idx[np.linspace(0, len(idx) - 1, min(ns, len(idx))).astype(int)]; per = {'vol': [], 'px': [], 'dp': []}; inf = {'vol': [], 'px': [], 'dp': []}
        for s in idx:
            Z = np.asarray(X[s, ::2])
            o = [check(Z[:, lo:lo + 11], QV[r], AV[b]) for b, lo in enumerate((22, 33, 74, 85))]
            ok = np.concatenate([a for a, _ in o]); info = np.concatenate([b for _, b in o]); per['vol'].append(ok[info].mean() if info.any() else np.nan); inf['vol'].append(info.mean())
            o = [check(Z[:, lo:lo + 11], QP[r], AP[sd].T, NW, True) for lo, sd in ((0, 0), (11, 1), (52, 0), (63, 1))]
            ok = np.concatenate([a for a, _ in o]); info = np.concatenate([b for _, b in o]); per['px'].append(ok[info].mean()); inf['px'].append(info.mean())
            o = [check(Z[:, lo:lo + 4], QD[r], QQ) for lo in (44, 96)]
            ok = np.concatenate([a for a, _ in o]); info = np.concatenate([b for _, b in o]); per['dp'].append(ok[info].mean()); inf['dp'].append(info.mean())
        out = []
        for k in per:
            a = np.array(per[k]); a = a[np.isfinite(a)]
            out.append(f'{k}: pass {a.mean():.4f} (seq min {a.min():.3f}, 5% {np.quantile(a, .05):.3f}) on informative rows {np.mean(inf[k]):.3f}' if len(a) else f'{k}: no informative rows')
        print(f'{nm} r{r} ({len(idx)} seq): ' + ' || '.join(out), flush=True)
