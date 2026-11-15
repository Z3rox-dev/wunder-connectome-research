"""Sign-robust co-movement check: direction of each instrument's price-block update = sign of the majority of column diff signs
(robust to monotone per-column transforms); plus event co-occurrence (activity coupling) and trade co-occurrence."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); UV = np.load(D + 'valid_unit.npy'); rng = np.random.default_rng(1); idx = rng.choice(len(VY), 500, replace=False)
def dirs(dx): s = np.sign(dx).sum(1); return np.sign(s)
R = {k: [] for k in ('c0', 'l1', 'l2', 'l5', 'l1r', 'act', 'tr', 'ev1', 'cbid0', 'cask0')}; U = []
for i in idx:
    x = np.asarray(VX[i], np.float32); dx = np.diff(x, axis=0)
    a = dirs(dx[:, 0:22]); b = dirs(dx[:, 52:74])
    ab, bb = dirs(dx[:, 0:11]), dirs(dx[:, 52:63]); aa, ba = dirs(dx[:, 11:22]), dirs(dx[:, 63:74])
    def c(p, q):
        m = (p != 0) | (q != 0); return np.corrcoef(p[m], q[m])[0, 1] if m.sum() > 50 and p[m].std() > 0 and q[m].std() > 0 else np.nan
    R['c0'].append(c(a, b)); R['l1'].append(c(a[1:], b[:-1])); R['l2'].append(c(a[2:], b[:-2])); R['l5'].append(c(a[5:], b[:-5])); R['l1r'].append(c(a[:-1], b[1:]))
    R['act'].append(np.corrcoef((a != 0).astype(float), (b != 0).astype(float))[0, 1])
    t0 = (np.abs(dx[:, 44:52]).sum(1) > 0).astype(float); t1 = (np.abs(dx[:, 96:104]).sum(1) > 0).astype(float); R['tr'].append(np.corrcoef(t0, t1)[0, 1])
    R['ev1'].append(np.corrcoef((a != 0).astype(float)[1:], (b != 0).astype(float)[:-1])[0, 1])
    R['cbid0'].append(c(ab, bb)); R['cask0'].append(c(aa, ba)); U.append(UV[i])
U = np.array(U)
for k, v in R.items():
    v = np.array(v, float); print(f'{k:6s} mean {np.nanmean(v):+.4f} sd {np.nanstd(v):.4f} | by regime ' + ' '.join(f'{u}:{np.nanmean(v[np.abs(U - u) < .03]):+.3f}' for u in (0.125, 0.241, 0.469, 0.657)))
print('legend: c0 = same-row direction corr i0 vs i1 price updates; l1/l2/l5 = i1 leads by k rows; l1r = i0 leads i1 by 1; act = co-occurrence of price updates; tr = co-occurrence of trades; ev1 = i1 update 1 row before i0 update; cbid0/cask0 = bid-only / ask-only blocks')
