"""Robust solve of the per-column log-slopes L[j, 0..98] from the gap-1 / gap-2 shift modes of stepA.py (aliases by log(m/n) are outliers)."""
import numpy as np
from scipy.optimize import least_squares
np.set_printoptions(linewidth=250, precision=3, suppress=True)
d = np.load('/workspace/cx/qt/slopes_raw.npz'); S = d['shift']; R = d['ratio']; N = d['N']; cols = d['cols']; NC = S.shape[1]
L = np.zeros((NC, 99)); stat = []
for j in range(NC):
    rows = []; 
    for g in range(2):
        for b in range(98 - g):
            if np.isfinite(S[g, j, b]) and R[g, j, b] > 1.05: rows.append((b, b + g + 1, S[g, j, b], min(R[g, j, b], 5.0)))
    rows = np.array(rows); i0 = rows[:, 0].astype(int); i1 = rows[:, 1].astype(int); y = rows[:, 2]; w = np.sqrt(rows[:, 3])
    s1 = np.where(np.isfinite(S[0, j]), S[0, j], 0.0); x0 = np.r_[0, np.cumsum(s1)]; x0 -= x0[49]
    def res(x): return np.r_[(x[i1] - x[i0] - y) * w, 1e-3 * (x[2:] - 2 * x[1:-1] + x[:-2]), x[49]]          # tiny smoothness ties unvisited bins
    r = least_squares(res, x0, loss='cauchy', f_scale=2e-3, max_nfev=200)
    L[j] = r.x; e = np.abs(r.x[i1] - r.x[i0] - y); stat.append(((e < 2e-3).mean(), len(y), (e > .05).sum()))
np.save('/workspace/cx/qt/L0.npy', L)
st = np.array(stat); print('share of shift observations fitted within 2e-3: per-column quantiles 10/50/90%', np.quantile(st[:, 0], [.1, .5, .9]), '| observations', int(st[:, 1].sum()), '| rejected (>0.05 off)', int(st[:, 2].sum()))
for j in (0, 4, 3, 11, 22, 33): print('col', cols[j], 'log-slope at bins 0,1,2,5,10,20,30,40,49,60,70,80,90,95,96,97,98:', L[j, [0, 1, 2, 5, 10, 20, 30, 40, 49, 60, 70, 80, 90, 95, 96, 97, 98]])
