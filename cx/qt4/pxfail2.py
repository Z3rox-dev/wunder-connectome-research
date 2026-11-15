"""Train r2 price failures: integrality vs ordering, which columns / bins, and comparison of bin occupancy train vs valid."""
import numpy as np, torch, collections
from scipy.special import ndtr
from scipy.stats import norm
KN = np.arange(100.0); px = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); QP = np.asarray(px['q']); AP = [np.asarray(px['A0']), np.asarray(px['A1'])]; NW = float(px['nw'])
def regimes(f): u = np.load(f); return np.argmin(np.abs(u[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
for nm, X, rg in (('train', np.load('/workspace/cx/data/train_x.npy', mmap_mode='r'), regimes('/workspace/cx/data/train_unit.npy')), ('valid', np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'), regimes('/workspace/cx/data/valid_unit.npy'))):
    R = 2; idx = np.flatnonzero(rg == R); idx = idx[np.linspace(0, len(idx) - 1, 30).astype(int)]; cnt = collections.Counter(); occ = np.zeros(99); failbins = np.zeros(99); nrow = 0; per = []
    for s in idx:
        Z16 = np.asarray(X[s, ::2]); fails = 0; tot = 0
        for lo, sd in ((0, 0), (11, 1), (52, 0), (63, 1)):
            z16 = Z16[:, lo:lo + 11]; z = z16.astype(np.float64); P = ndtr(z) * 99; k = np.clip(np.floor(P), 0, 98).astype(int); q = QP[R]; M = AP[sd].T / NW
            dz = 0.5 * np.spacing(np.abs(z16)).astype(np.float64); du = np.abs(np.interp(ndtr(z + dz) * 99, KN, q) - np.interp(ndtr(z - dz) * 99, KN, q)) / 2; bnd = du @ np.abs(M) + .02
            x = np.interp(P, KN, q) @ M; dev = np.abs(x - np.round(x)); info = bnd.max(1) < .3; integ = (dev <= bnd).all(1); order = (np.diff(np.round(x)[:, 1:], axis=1) < 0).all(1)
            for a, b in zip(integ[info], order[info]): cnt[(bool(a), bool(b))] += 1
            bad = info & ~integ; np.add.at(occ, k[info].ravel(), 1); np.add.at(failbins, k[bad].ravel(), 1); fails += (info & ~(integ & order)).sum(); tot += info.sum()
        per.append((fails / max(tot, 1), s))
    T = sum(cnt.values()); print(f'{nm} r2: informative side-rows {T}: integer&ordered {cnt[(True, True)] / T:.4f}, integer but NOT ordered {cnt[(True, False)] / T:.4f}, non-integer {(cnt[(False, True)] + cnt[(False, False)]) / T:.4f}')
    rate = failbins / np.maximum(occ, 1); top = np.argsort(-failbins)[:10]
    print('   bins with most non-integer occurrences (bin: occupancy share, fail rate):', [(int(b), round(occ[b] / occ.sum(), 4), round(rate[b], 3)) for b in top])
    per.sort(reverse=True); print('   worst sequences (fail share, seq):', [(round(a, 3), int(b)) for a, b in per[:6]])
