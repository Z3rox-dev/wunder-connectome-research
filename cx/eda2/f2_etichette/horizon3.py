"""P (constant within event interval n) vs last-depleted level L at ROW e_n + H (labels computed at events, forward filled?)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx/eda2/f2_etichette')
from recon import recon, U
u = float(sys.argv[1]) if len(sys.argv) > 1 else 0.657
ids = np.flatnonzero(np.abs(U - u) < .01)[:25]
R = [recon(g) for g in ids]
Hs = [0, 1, 2, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 1000]
res = {H: [] for H in Hs}; res2 = {H: [] for H in Hs}
for r in R:
    b, a, P, e = r['b'], r['a'], r['P'], np.r_[0, r['e']]
    T = len(P); Lr = np.zeros(T); cur = (a[0] + b[0]) / 2
    for t in range(1, T):
        da = a[t] - a[t - 1]; db = b[t] - b[t - 1]
        if da > 0: cur = a[t - 1] + da - 1
        elif db < 0: cur = b[t - 1] + db + 1
        Lr[t] = cur
    ev_rows = e[1:]
    for H in Hs:
        t = ev_rows + H; ok = t < T
        res[H].append((P[ev_rows[ok]] == Lr[t[ok]]).mean())
        res2[H].append((P[ev_rows[ok]] - (a[t[ok]] + b[t[ok]]) / 2))
for H in Hs:
    d = np.concatenate(res2[H]); print(f'H {H:5d} rows: P==L {np.mean(res[H]):.4f} |P-mid|<=.5 {np.mean(np.abs(d)<=.5):.4f}')
