"""Price block, step B2: additive constant of the map per regime (one scalar c0: m = A^T (G(P) + c0) / |w| must be integer on all 22 coordinates), then integrality of states."""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=250, precision=3, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); cols = list(range(22)) + list(range(52, 74))
g = np.load('/workspace/cx/qt2/G3.npz'); DQ = g['dq']; a = np.load('/workspace/cx/qt2/A_px.npz'); A0, A1, nw = a['A0'], a['A1'], float(a['nw']); QQ = [np.concatenate([[0], np.cumsum(DQ[r])]) for r in range(4)]
T = np.concatenate([A0.sum(1), A1.sum(1)]) / nw          # shift of the 22 decoded coordinates per unit of c0
def dec(s, R):
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols]).astype(np.float64); P = ndtr(z) * 99
    u = np.interp(P, np.arange(100.0), QQ[R]) / nw; ok = (P.min(1) >= 1 - 1e-9) & (P.max(1) <= 98 + 1e-9)
    return np.concatenate([u[:, 0:11] @ A0.T, u[:, 11:22] @ A1.T, u[:, 22:33] @ A0.T, u[:, 33:44] @ A1.T], 1), ok
C0 = np.zeros(4)
for R in range(4):
    M = []; OK = []
    for s in np.flatnonzero(rv == R)[:6]: m, ok = dec(s, R); M.append(m); OK.append(ok)
    M = np.concatenate(M); OK = np.concatenate(OK); st, c = np.unique(np.round(M[OK][:, :22], 3), axis=0, return_counts=True); o = np.argsort(-c)[:40]; S = st[o]; wt = c[o] / c[o].sum()
    best = (9, 0)
    for half in (1, 2):
        grid = np.arange(-400, 400, 2e-3); cost = np.zeros(len(grid))
        for i in range(0, len(grid), 20000):
            gg = grid[i:i + 20000]; X = (S[None] + gg[:, None, None] * T[None, None]) * half; cost[i:i + 20000] = ((np.abs(X - np.round(X)).max(-1)) * wt[None]).sum(1)
        j = cost.argmin(); print(f'r{R}: grid 1/{half}: best c0 {grid[j]:.3f} weighted max-deviation {cost[j]:.4f} (second-best region {np.sort(cost)[len(cost) // 100]:.3f})')
        if cost[j] < best[0] - 1e-3: best = (cost[j], grid[j], half)
    c0 = best[1]; C0[R] = c0; X = M[:, :22] + c0 * T[None]; fr = np.abs(X * best[2] - np.round(X * best[2])).max(1); b = S[0] + c0 * T
    print(f'   chosen c0 {c0:.3f} (grid 1/{best[2]}): rows with all 22 coordinates on the grid within .03: {np.mean(fr[OK] < .03):.4f}\n   base state bid {b[:11].round(2)}\n              ask {b[11:].round(2)}')
np.save('/workspace/cx/qt2/c0.npy', C0)
