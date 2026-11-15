"""Rank order of the 10 level sources per side from EXACT copies of |n| (volumes) on multi-source events: share of events with |n_t[m]| == |n_{t-1}[k]|; best Hamiltonian path over sources 1..10
starting at source 1 (best level).  Also: sign of each source, and direction (up-shift = new rank k takes old rank k+1)."""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
d = torch.load('/workspace/cx/runs/qtd_v2.pt', weights_only=False); L = d['L'].numpy(); A = d['A'].numpy(); KN = np.arange(100.0)
C0 = {0: -1682075.114, 1: -8723.393, 2: -230433.731, 3: -22929.666}
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
np.set_printoptions(linewidth=220, precision=3, suppress=True)
for R in [int(x) for x in sys.argv[1].split(',')]:
    q = np.concatenate([[0], np.cumsum(np.exp(L[R]))])
    for sd in (0, 1):
        NB = []; NA = []; SG = []
        for s in np.flatnonzero(rv == R)[5:25]:
            t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(22 + 11 * sd, 33 + 11 * sd)]); P = ndtr(np.column_stack([t[n_].to_numpy() for n_ in t.column_names]).astype(np.float64)) * 99
            body = ((P >= 1) & (P <= 98)).all(1) if R != 3 else np.ones(len(P), bool)
            n = np.round((np.interp(P, KN, q) + C0[R]) @ A[sd]); SG.append(np.sign(np.median(n[body], 0))); dn = np.diff(n, axis=0); ch = ((np.abs(dn) > .5).sum(1) >= 3) & body[1:] & body[:-1]
            NB.append(np.abs(n[:-1][ch])); NA.append(np.abs(n[1:][ch]))
        NB = np.concatenate(NB); NA = np.concatenate(NA); sign = np.sign(np.sum(SG, 0)).astype(int)
        S = np.array([[np.mean(NA[:, m] == NB[:, k]) if k != m else 0 for m in range(11)] for k in range(11)])
        W = S + S.T; nodes = list(range(1, 11)); n_ = 10; idx = {v: i for i, v in enumerate(nodes)}; Wn = W[np.ix_(nodes, nodes)]
        dp = np.full((1 << n_, n_), -1e9); par = np.full((1 << n_, n_), -1, int); dp[1 << 0, 0] = 0          # start at source 1
        for msk in range(1 << n_):
            for i in range(n_):
                if dp[msk, i] < -1e8: continue
                for j in range(n_):
                    if (msk >> j) & 1: continue
                    v = dp[msk, i] + Wn[i, j]
                    if v > dp[msk | (1 << j), j]: dp[msk | (1 << j), j] = v; par[msk | (1 << j), j] = i
        full = (1 << n_) - 1; j = int(dp[full].argmax()); path = []; msk = full
        while j >= 0: path.append(nodes[j]); pj = par[msk, j]; msk ^= 1 << j; j = pj
        path = path[::-1]; links = [W[path[i], path[i + 1]] for i in range(9)]
        up = [S[path[i + 1], path[i]] for i in range(9)]; down = [S[path[i], path[i + 1]] for i in range(9)]
        print(f'R{R} {"bid" if sd == 0 else "ask"}: events {len(NB)} | rank order (1 = best): {path} | signs of sources 0..10 {sign.tolist()}')
        print(f'     link strength {np.round(links, 3).tolist()}\n     up-shift share (old rank k+1 -> new rank k) {np.round(up, 3).tolist()}\n     down-shift share {np.round(down, 3).tolist()}\n     echo source 0 copies: old 0 -> new 1 {S[0, 1]:.3f}, old 1 -> new 0 {S[1, 0]:.3f}', flush=True)
