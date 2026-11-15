"""Absolute integer volumes with the scalar c0: n = (G(p) + c0) @ A.  Per source: share of rows with n integer, min / median / max, share <= 0, share == 0.
Then exact-copy matrix on multi-source events: share of events with n_t[m] == n_{t-1}[k] (k != m), best rank chain."""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
d = torch.load('/workspace/cx/runs/qtd_v2.pt', weights_only=False); L = d['L'].numpy(); A = d['A'].numpy(); KN = np.arange(100.0)
C0 = {0: -1682075.114, 1: -8723.393, 2: -230433.731, 3: -22929.666}
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
np.set_printoptions(linewidth=220, precision=3, suppress=True); R = int(sys.argv[1])
q = np.concatenate([[0], np.cumsum(np.exp(L[R]))])
for sd in (0, 1):
    NS = []; NB = []; NA = []
    for s in np.flatnonzero(rv == R)[5:25]:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(22 + 11 * sd, 33 + 11 * sd)]); P = ndtr(np.column_stack([t[n_].to_numpy() for n_ in t.column_names]).astype(np.float64)) * 99
        body = ((P >= 1) & (P <= 98)).all(1) if R != 3 else np.ones(len(P), bool)
        n = (np.interp(P, KN, q) + C0[R]) @ A[sd]; NS.append(n[body]); dn = np.diff(n, axis=0); ch = ((np.abs(dn) > .5).sum(1) >= 2) & body[1:] & body[:-1]; NB.append(np.round(n[:-1][ch])); NA.append(np.round(n[1:][ch]))
    N = np.concatenate(NS); fr = np.abs(N - np.round(N)); Ni = np.round(N)
    print(f'=== R{R} side {"bid" if sd == 0 else "ask"}: rows {len(N)}, integer share {np.mean(fr.max(1) < .02):.4f}')
    for k in range(11): print(f'   source {k:2d}: min {Ni[:, k].min():9.0f}  median {np.median(Ni[:, k]):9.0f}  max {Ni[:, k].max():9.0f} | share <=0 {np.mean(Ni[:, k] <= 0):.3f}  ==0 {np.mean(Ni[:, k] == 0):.3f}')
    NB = np.concatenate(NB); NA = np.concatenate(NA); E = len(NB); S = np.array([[np.mean(NA[:, m] == NB[:, k]) if k != m else 0 for m in range(11)] for k in range(11)])
    print('   exact copies n_t[m] == n_{t-1}[k] (share of multi-source events), rows k old, cols m new:'); print(S)
