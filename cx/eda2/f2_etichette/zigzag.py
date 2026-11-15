"""Exact-match test of candidate definitions of the reference price P on large tick rows (reconstructed path)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx/eda2/f2_etichette')
from recon import recon, U
u = float(sys.argv[1]) if len(sys.argv) > 1 else 0.657
ids = np.flatnonzero(np.abs(U - u) < .01)[:20]
acc = {}; w = {}
def add(k, v, m):
    acc.setdefault(k, []).append(v.mean()); acc.setdefault(k + '|scored', []).append(v[m].mean() if m.any() else np.nan)
for g in ids:
    r = recon(g); b, a, P, s, m, y = r['b'], r['a'], r['P'], r['s'], r['m'], r['y']; T = len(P)
    Lr = np.zeros(T); cur = (a[0] + b[0]) / 2
    for t in range(1, T):
        da = a[t] - a[t-1]; db = b[t] - b[t-1]
        if da > 0: cur = a[t-1] + da - 1
        elif db < 0: cur = b[t-1] + db + 1
        Lr[t] = cur
    # compress L into change points
    chg = np.r_[0, np.flatnonzero(Lr[1:] != Lr[:-1]) + 1]; vals = Lr[chg]
    idx = np.searchsorted(chg, np.arange(T), side='right') - 1     # current L segment
    nseg = len(vals)
    # zigzag pivot from segment j: follow while direction consistent
    piv = np.zeros(nseg); j = nseg - 1; piv[-1] = vals[-1]
    # direction of next move from j
    dirn = np.r_[np.sign(np.diff(vals)), 0]
    for j in range(nseg - 2, -1, -1):
        piv[j] = piv[j + 1] if (dirn[j] != 0 and dirn[j + 1] == dirn[j]) else vals[j + 1]
    nxt = np.r_[vals[1:], vals[-1]]
    rows = np.arange(99, T - 2000); mm = m[rows]
    add('P == L_now', P[rows] == Lr[rows], mm)
    add('P == L_next', P[rows] == nxt[idx[rows]], mm)
    add('P == zigzag pivot (next leg end)', P[rows] == piv[idx[rows]], mm)
    pv2 = np.where(dirn[idx] != 0, piv[idx], Lr)
    # touch rows only stats
    tr = y[rows].max(1) <= 0
    add('touch: P == L_now', (P[rows] == Lr[rows])[tr], mm[tr])
    add('run: P == zigzag pivot', (P[rows] == piv[idx[rows]])[~tr], mm[~tr])
for k, v in acc.items(): print(f'{k:40s} {np.nanmean(v):.4f}')
