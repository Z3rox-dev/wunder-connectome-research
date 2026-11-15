"""P at each event vs last-emptied level / mid at a TIME horizon (time from a0: dt ~ exp(3*a0))."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx/eda2/f2_etichette')
from recon import recon, U, f
u = float(sys.argv[1]) if len(sys.argv) > 1 else 0.657
ids = np.flatnonzero(np.abs(U - u) < .01)[:20]
Ts = [0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]
res = {T: [] for T in Ts}; res2 = {T: [] for T in Ts}
for g in ids:
    r = recon(g); b, a, P = r['b'], r['a'], r['P']; e = r['e']
    a0 = f.read_row_group(g, columns=['a0']).to_pandas().values[:, 0].astype(np.float64)
    tm = np.cumsum(np.exp(3 * a0)); tm = tm / np.median(np.diff(tm))     # time in median-row units
    n = len(P); Lr = np.zeros(n); cur = (a[0] + b[0]) / 2
    for t in range(1, n):
        da = a[t] - a[t-1]; db = b[t] - b[t-1]
        if da > 0: cur = a[t-1] + da - 1
        elif db < 0: cur = b[t-1] + db + 1
        Lr[t] = cur
    for T in Ts:
        j = np.searchsorted(tm, tm[e] + T * 1.0); ok = j < n
        res[T].append((P[e[ok]] == Lr[j[ok]]).mean()); res2[T].append(np.abs(P[e[ok]] - (a[j[ok]] + b[j[ok]]) / 2) <= .5)
for T in Ts: print(f'T {T:6} median-rows: P==L(t+T) {np.mean(res[T]):.4f}  |P-mid(t+T)|<=.5 {np.mean(np.concatenate(res2[T])):.4f}')
