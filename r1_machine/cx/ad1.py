"""Upper bound of cross-sequence readout adaptation (analysis only, never deployed): honest WL5 student on V2 scored rows, r1-r3.
features = [p0, p1, 94 marginal log-probs, 1]; ridge on the residual y - p with weights |y| (true labels, true mask = optimistic).
(a) online: sequences in random order, coefficients from the sequences already seen; (b) static cross-fit halves."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
z = np.load('/dev/shm/lvl/dumpW5T.npz'); seq = z['seq']; row = z['row']; O = z['out'].astype(np.float64)
Y = np.load(D + 'valid_y.npy', mmap_mode='r')
y = np.zeros((len(seq), 2)); us, st = np.unique(seq, return_index=True)
for s in us:
    q = seq == s; y[q] = np.clip(np.asarray(Y[s])[row[q]].astype(np.float64), -2, 2)
reg = RV[seq]; p = np.clip(O[:, :2], -2, 2)
def wp(yy, pp):
    out = []
    for k in (0, 1):
        w = np.abs(yy[:, k]); s = w.sum(); my = (w * yy[:, k]).sum() / s; mp = (w * pp[:, k]).sum() / s
        cov = (w * (yy[:, k] - my) * (pp[:, k] - mp)).sum(); out.append(cov / np.sqrt((w * (yy[:, k] - my) ** 2).sum() * (w * (pp[:, k] - mp) ** 2).sum()))
    return float(np.mean(out))
for nf, lab in ((2, 'p only'), (96, 'p + marginals')):
    X = np.concatenate([O[:, :nf], np.ones((len(O), 1))], 1); F = X.shape[1]
    print(f'\n### features: {lab} ({F})')
    for r in (1, 2, 3):
        qr = reg == r; sr = np.unique(seq[qr]); base = wp(y[qr], p[qr])
        for lam in (1e2, 1e3, 1e4):
            res = []
            for rep in range(3):
                rs = np.random.RandomState(rep); order = rs.permutation(sr); pn = p.copy()
                A = [np.eye(F) * lam for _ in (0, 1)]; b = [np.zeros(F) for _ in (0, 1)]
                for i, s in enumerate(order):
                    q = np.flatnonzero(seq == s) if False else None
                # vectorised by sequence blocks
                idx_by = {s: np.flatnonzero((seq == s)) for s in order} if rep == 0 else idx_by
                for i, s in enumerate(order):
                    ii = idx_by[s]; Xs = X[ii]
                    for k in (0, 1):
                        if i >= 5: pn[ii, k] = p[ii, k] + Xs @ np.linalg.solve(A[k], b[k])
                        w = np.abs(y[ii, k]); A[k] += (Xs * w[:, None]).T @ Xs; b[k] += (Xs * w[:, None]).T @ (y[ii, k] - p[ii, k])
                res.append(wp(y[qr], np.clip(pn[qr], -2, 2)) - base)
            # static cross-fit
            rs = np.random.RandomState(9); h = rs.permutation(sr); h1 = set(h[:len(h) // 2]); in1 = np.array([s in h1 for s in seq[qr]]); ps = p[qr].copy(); Xr = X[qr]; yr = y[qr]; pr = p[qr]
            for a, bq in ((in1, ~in1), (~in1, in1)):
                for k in (0, 1):
                    w = np.abs(yr[a, k]); beta = np.linalg.solve((Xr[a] * w[:, None]).T @ Xr[a] + np.eye(F) * lam, (Xr[a] * w[:, None]).T @ (yr[a, k] - pr[a, k])); ps[bq, k] = pr[bq, k] + Xr[bq] @ beta
            print(f'r{r} base {base:.4f} lam {lam:.0e}: online {np.mean(res) * 1e4:+6.1f} bp (reps {" ".join(f"{v * 1e4:+.1f}" for v in res)}) | static half->half {(wp(yr, np.clip(ps, -2, 2)) - base) * 1e4:+6.1f} bp', flush=True)
