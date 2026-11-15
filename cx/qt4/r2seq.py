"""Per-sequence integrality of single-source volume increments with the qtd.pt map (unit per regime) -> bimodality = several maps inside one regime?  usage: r2seq.py R NSEQ"""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
d = torch.load('/workspace/cx/runs/qtd.pt'); L = d['L'].numpy(); A = d['A'].numpy(); sl = np.exp(L); cum = np.concatenate([np.zeros((4, 1)), np.cumsum(sl, 1)], 1)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); UNIT = [1.21875, 0.41962, 0.10597, 0.13767]
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); R = int(sys.argv[1]); NS = int(sys.argv[2]); res = []
for s in np.flatnonzero(rv == R)[:NS]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(22, 44)] + [FEATURE_COLUMNS[c] for c in range(74, 96)]); Z = np.column_stack([t[n_].to_numpy() for n_ in t.column_names]).astype(np.float64); row = [s, U[s]]
    for bi in range(4):
        P = ndtr(Z[:, 11 * bi:11 * bi + 11]) * 99; B = np.clip(np.floor(P), 0, 98).astype(int); n = (cum[R][B] + (P - B) * sl[R][B]) @ A[bi] / UNIT[R]
        dn = np.diff(n, axis=0); ext = ((B == 0) | (B == 98)).any(1); ok = (np.abs(dn) > 1e-6).any(1) & ~(ext[1:] | ext[:-1]); D = dn[ok]; mx = np.abs(D).max(1)
        sg = (np.abs(D) > .02 * mx[:, None]).sum(1) == 1; v = D[sg][np.abs(D[sg]) > .02 * mx[sg][:, None]]; row.append(np.mean(np.abs(v - np.round(v)) < .03) if len(v) > 20 else np.nan)
    res.append(row)
res = np.array(res); np.set_printoptions(linewidth=200, precision=3, suppress=True)
print('seq, unit, share i0bid i0ask i1bid i1ask'); print(res[:40])
for bi in range(4): h = res[:, 2 + bi]; h = h[np.isfinite(h)]; print(f'block {bi}: histogram of per-seq share', np.histogram(h, bins=[0, .2, .4, .6, .8, .9, .95, .99, 1.01])[0])
print('distinct tick units in this regime:', np.unique(np.round(res[:, 1], 5)))
