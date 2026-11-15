"""Rank chain of the volume sources: share matrix S[k,m] (modal-difference share, shift.py), W = S + S^T, best Hamiltonian path (DP over subsets) = depth order.  usage: chains.py R side"""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
o = np.load('vrefit_out.npz'); Q = o['Q']; A = [o['A0'], o['A1']]; KN = np.arange(100.0)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
R = int(sys.argv[1]); sd = int(sys.argv[2]); lo = 22 + 11 * sd; NB = []; NA = []
for s in np.flatnonzero(rv == R)[:30]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(lo, lo + 11)]); P = ndtr(np.column_stack([t[n_].to_numpy() for n_ in t.column_names]).astype(np.float64)) * 99
    ok = ((P >= 1) & (P <= 98)).all(1) if R in (0, 1) else np.ones(len(P), bool)
    n = np.round(np.interp(P, KN, Q[R]) @ A[sd], 3); dn = np.diff(n, axis=0); ch = ((np.abs(dn) > .5).sum(1) >= 3) & ok[1:] & ok[:-1]; NB.append(n[:-1][ch]); NA.append(n[1:][ch])
NB = np.concatenate(NB); NA = np.concatenate(NA); E = len(NB); S = np.zeros((11, 11))
for k in range(11):
    for m in range(11):
        if k != m: d = np.round(NA[:, m] - NB[:, k], 2); _, c = np.unique(d, return_counts=True); S[k, m] = c.max() / E
W = S + S.T; base = np.median(W[W > 0]); np.set_printoptions(linewidth=220, precision=2, suppress=True)
# best Hamiltonian path
n = 11; dp = np.full((1 << n, n), -1e9); par = np.full((1 << n, n), -1, int)
for i in range(n): dp[1 << i, i] = 0
for msk in range(1 << n):
    for i in range(n):
        if dp[msk, i] < -1e8 or not (msk >> i) & 1: continue
        for j in range(n):
            if (msk >> j) & 1: continue
            v = dp[msk, i] + W[i, j]
            if v > dp[msk | (1 << j), j]: dp[msk | (1 << j), j] = v; par[msk | (1 << j), j] = i
full = (1 << n) - 1; j = int(dp[full].argmax()); path = []; msk = full
while j >= 0: path.append(j); pj = par[msk, j]; msk ^= 1 << j; j = pj
path = path[::-1]; links = [W[path[i], path[i + 1]] for i in range(n - 1)]
print(f'R{R} side {sd}: events {E}; background share ~{base:.3f}; best chain {path}; link strengths {np.round(links, 3).tolist()}')
strong = [(k, m, round(W[k, m], 3)) for k in range(11) for m in range(k + 1, 11) if W[k, m] > 4 * base]; print('   strong links:', strong)
