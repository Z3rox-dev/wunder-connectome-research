"""runs/qtd_v3.pt = runs/qtd_v2.pt + c0 (4, full precision: LS on the 22 integer constraints), sign (2,11) (volume = sign * n, 0 = echo), rank (2,10) (sources in rank order, 1 = best),
lmed / lsc (4 regimes x 4 blocks x 10 ranks) = median / robust scale (IQR/1.349) of log2(volume in lots) on valid body rows.  Decode: n = (cum[L](p) + c0[r]) @ A[block]."""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
d = torch.load('/workspace/cx/runs/qtd_v2.pt', weights_only=False); off = d['off'].numpy(); A = d['A'].numpy(); L = d['L'].numpy(); KN = np.arange(100.0)
T = np.concatenate([A[0].sum(0), A[1].sum(0)]); C0a = [-1682075.114, -8723.393, -230433.731, -22929.666]; C0 = np.zeros(4)
for r in range(4):
    f = np.concatenate([(off[r, 0] + off[r, 2]) / 2, (off[r, 1] + off[r, 3]) / 2]); m = np.round(C0a[r] * T - f); C0[r] = np.sum(T * (f + m)) / np.sum(T * T)
    e = C0[r] * T - f; e = e - np.round(e); print(f'r{r}: c0 {C0[r]:.6f} (approx {C0a[r]}) max residual {np.abs(e).max():.2e}')
SIGN = np.array([[0, -1, 1, 1, -1, 1, 1, -1, -1, 1, -1], [0, -1, 1, -1, -1, 1, -1, 1, -1, 1, 1]], np.int64)
RANK = np.array([[1, 2, 9, 4, 8, 3, 6, 7, 5, 10], [1, 2, 4, 8, 6, 5, 9, 3, 7, 10]], np.int64)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
LMED = np.zeros((4, 4, 10)); LSC = np.ones((4, 4, 10)); chk = {}
for r in range(4):
    q = np.concatenate([[0], np.cumsum(np.exp(L[r]))]); V = [[] for _ in range(4)]
    for s in np.flatnonzero(rv == r)[30:70]:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in list(range(22, 44)) + list(range(74, 96))]); P = ndtr(np.column_stack([t[n_].to_numpy() for n_ in t.column_names]).astype(np.float64)) * 99
        for b in range(4):
            Pb = P[::5, 11 * b:11 * b + 11]; body = ((Pb >= 1) & (Pb <= 98)).all(1); n = np.round((np.interp(Pb[body], KN, q) + C0[r]) @ A[b]); sd = b % 2
            V[b].append(SIGN[sd][RANK[sd]][None] * n[:, RANK[sd]])
    for b in range(4):
        v = np.concatenate(V[b]); chk[(r, b)] = (float((v >= 1).mean()), float(v.min())); lv = np.log2(np.maximum(v, 1))
        LMED[r, b] = np.median(lv, 0); LSC[r, b] = np.maximum((np.quantile(lv, .75, 0) - np.quantile(lv, .25, 0)) / 1.349, 1e-3)
        print(f'r{r} block {b}: volume >= 1 lot in {chk[(r, b)][0]:.5f} of rows (min {chk[(r, b)][1]:.0f}) | log2 median by rank {LMED[r, b].round(2)} | scale {LSC[r, b].round(2)}', flush=True)
out = dict(d); out.update(c0=torch.tensor(C0), sign=torch.tensor(SIGN), rank=torch.tensor(RANK), lmed=torch.tensor(LMED), lsc=torch.tensor(LSC),
                         note=d['note'] + ' | v3 (workspace-65): n = (cum[L](p) + c0[r]) @ A[block] integer lots (absolute); volume of rank k = sign[side, rank[side, k-1]] * n[rank[side, k-1]], side = block % 2; source 0 = echo')
torch.save(out, '/workspace/cx/runs/qtd_v3.pt'); print('saved runs/qtd_v3.pt')
