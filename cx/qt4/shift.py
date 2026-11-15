"""Rank-shift structure of the volume sources: on rows where >= 3 sources change, d[k->m] = n_t[m] - n_{t-1}[k]; if source m takes the old value of source k (rank shift),
d[k->m] is a CONSTANT (= offset difference) over events -> share of the modal value.  usage: shift.py R side"""
import numpy as np, sys, pyarrow.parquet as pq, collections
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
o = np.load('vrefit_out.npz'); Q = o['Q']; A = [o['A0'], o['A1']]; KN = np.arange(100.0)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
R = int(sys.argv[1]); sd = int(sys.argv[2]); lo = 22 + 11 * sd; NB = []; NA = []
for s in np.flatnonzero(rv == R)[:40]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(lo, lo + 11)]); P = ndtr(np.column_stack([t[n_].to_numpy() for n_ in t.column_names]).astype(np.float64)) * 99
    if R in (0, 1): ok = ((P >= 1) & (P <= 98)).all(1)
    else: ok = np.ones(len(P), bool)
    n = np.round(np.interp(P, KN, Q[R]) @ A[sd], 3); dn = np.diff(n, axis=0); ch = (np.abs(dn) > .5).sum(1) >= 3; ch &= ok[1:] & ok[:-1]; NB.append(n[:-1][ch]); NA.append(n[1:][ch])
NB = np.concatenate(NB); NA = np.concatenate(NA); E = len(NB); print(f'R{R} side {sd}: multi-source events {E}')
M = np.zeros((11, 11)); V = np.zeros((11, 11))
for k in range(11):
    for m in range(11):
        if k == m: continue
        d = np.round(NA[:, m] - NB[:, k], 2); vals, c = np.unique(d, return_counts=True); j = c.argmax(); M[k, m] = c[j] / E; V[k, m] = vals[j]
np.set_printoptions(linewidth=220, precision=3, suppress=True)
print('share of events where n_t[m] - n_{t-1}[k] equals its modal value (rows k = old source, cols m = new source):'); print(M)
for k in range(11):
    m = int(M[k].argmax()); print(f'   old source {k:2d} -> new source {m:2d}: share {M[k, m]:.3f} (2nd {np.sort(M[k])[-2]:.3f}), offset difference {V[k, m]:.2f}')
