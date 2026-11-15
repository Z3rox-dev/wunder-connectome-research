"""Distribution of P_t - mid_{t+H} for row and event horizons (large tick, reconstructed path)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx/eda2/f2_etichette')
from recon import recon, U
ids = np.flatnonzero(np.abs(U - 0.657) < .01)[:25]
R = [recon(g) for g in ids]
def stat(name, D):
    D = np.concatenate(D); v, c = np.unique(D, return_counts=True); o = np.argsort(-c)[:5]
    print(f'{name:14s} exact-0 {np.mean(D==0):.3f} |d|<=.5 {np.mean(np.abs(D)<=.5):.3f}  top', [(v[i], round(c[i]/len(D), 3)) for i in o])
for H in (1, 10, 100, 300, 1000, 3000):
    D = [(r['P'][99:-H] - (r['a'][99 + H:] + r['b'][99 + H:]) / 2) for r in R]; stat(f'rows {H}', D)
for H in (1, 2, 3, 5, 10, 20, 50):
    D = []
    for r in R:
        e = np.r_[0, r['e']]; n = np.searchsorted(e, np.arange(len(r['P'])), side='right') - 1   # event index of interval
        tgt = n + H; ok = (tgt < len(e)) & (np.arange(len(n)) >= 99); row = e[np.minimum(tgt, len(e) - 1)]
        D.append((r['P'] - (r['a'][row] + r['b'][row]) / 2)[ok])
    stat(f'events {H}', D)
# how long is P constant?  (P-change events per sequence; rows between changes)
gaps = np.concatenate([np.diff(np.flatnonzero(np.r_[True, r['P'][1:] != r['P'][:-1]])) for r in R])
print('rows between P changes: quantiles 10/50/90', np.percentile(gaps, [10, 50, 90]), 'mean', gaps.mean())
