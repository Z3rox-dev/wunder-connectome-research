"""Temporary v3 volume table for smoke tests: qtd_v2 + c0 (rounded values reported by the other session), signs, ranks, and log2-volume medians/scales from a valid sample (body rows)."""
import numpy as np, torch, sys, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
d = torch.load('/workspace/cx/runs/qtd_v2.pt', weights_only=False); c0 = np.array([-1682075.114, -8723.393, -230433.731, -22929.666])
rank = np.array([[1, 2, 9, 4, 8, 3, 6, 7, 5, 10], [1, 2, 4, 8, 6, 5, 9, 3, 7, 10]]); sign = np.array([[0, -1, 1, 1, -1, 1, 1, -1, -1, 1, -1], [0, -1, 1, -1, -1, 1, -1, 1, -1, 1, 1.]])
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
L = np.asarray(d['L'], np.float64); A = np.asarray(d['A'], np.float64); lmed = np.zeros((4, 4, 10)); lsc = np.ones((4, 4, 10)); np.set_printoptions(linewidth=220, precision=2, suppress=True)
for R in range(4):
    sl = np.exp(L[R]); cum = np.concatenate([[0], np.cumsum(sl)]); seqs = np.flatnonzero(rv == R)[::12][:30]
    for bi, lo in enumerate((22, 33, 74, 85)):
        z = np.concatenate([np.column_stack([pf.read_row_group(int(s), columns=FEATURE_COLUMNS[lo:lo + 11])[c].to_numpy() for c in FEATURE_COLUMNS[lo:lo + 11]]) for s in seqs]).astype(np.float64)[::5]
        pc = ndtr(z) * 99; j = np.clip(np.floor(pc), 0, 98).astype(int); n = (cum[j] + (pc - j) * sl[j] + c0[R]) @ A[bi]; body = (pc.min(1) > 1) & (pc.max(1) < 98); v = (n[:, rank[bi % 2]] * sign[bi % 2][rank[bi % 2]])[body]
        lv = np.log2(np.clip(v, .5, None)); q = np.quantile(lv, [.25, .5, .75], axis=0); lmed[R, bi] = q[1]; lsc[R, bi] = np.maximum((q[2] - q[0]) / 1.35, .5)
        if bi < 2: print(f'r{R} block {bi}: integer volumes (all 10 ranks within .03): {np.mean(np.abs(v - np.round(v)).max(1) < .03):.4f} | min {v.min(0).round(1)} | median lots by rank {np.median(v, 0).round(0)}')
out = dict(d); out.update(c0=torch.tensor(c0), rank=torch.tensor(rank), sign=torch.tensor(sign), lmed=torch.tensor(lmed), lsc=torch.tensor(lsc)); torch.save(out, '/workspace/cx/runs/qtd_v3tmp.pt'); print('saved runs/qtd_v3tmp.pt')
