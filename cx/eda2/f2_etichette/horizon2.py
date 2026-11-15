"""P vs 'last depleted level' L (price of the last best level that was emptied) at event n+H."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx/eda2/f2_etichette')
from recon import recon, U
u = float(sys.argv[1]) if len(sys.argv) > 1 else 0.657
ids = np.flatnonzero(np.abs(U - u) < .01)[:25]
R = [recon(g) for g in ids]
res = {H: [] for H in range(0, 41)}
for r in R:
    b, a, P, e = r['b'], r['a'], r['P'], np.r_[0, r['e']]
    L = np.zeros(len(e)); cur = (a[0] + b[0]) / 2
    for j in range(1, len(e)):
        k = e[j]; da = a[k] - a[k - 1]; db = b[k] - b[k - 1]
        if da > 0: cur = a[k - 1] + da - 1      # ask level(s) emptied: last emptied = new ask - 1
        elif db < 0: cur = b[k - 1] + db + 1
        L[j] = cur
    n = np.searchsorted(e, np.arange(len(P)), side='right') - 1
    for H in res:
        t = n + H; ok = (t < len(e)) & (np.arange(len(P)) >= 99)
        res[H].append((P[ok] == L[t[ok]]).mean())
for H in res: print(H, round(float(np.mean(res[H])), 4), end=' | ')
print()
