"""11-10: assemble the exact volume decode  runs/qtd.pt :  L (4 regimes, 99 log-slopes of the per-regime quantile map), A (4 blocks, 11x11 orthogonal mixing),
robust level centre / scale and increment scale per (regime, block, source) measured on float32 valid data."""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=250, precision=3, suppress=True)
BLOCKS = ((22, 33), (33, 44), (74, 85), (85, 96)); L = np.load('/workspace/cx/qt/Lreg.npy'); A = np.stack([np.load(f'/workspace/cx/qt/A_b{b}.npy') for b in ('0_2', '1_3', '0_2', '1_3')])      # one orthogonal mixing per side, shared by i0 and i1 (joint fits)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); rs = np.random.RandomState(2)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); ALLC = [c for a, b in BLOCKS for c in range(a, b)]
med = np.zeros((4, 4, 11)); iqr = np.ones((4, 4, 11)); dsc = np.ones((4, 4, 11)); NSEQ = int(sys.argv[1]) if len(sys.argv) > 1 else 60
for r in range(4):
    sl = np.exp(L[r]); cum = np.r_[0, np.cumsum(sl)]; idx = np.sort(np.flatnonzero(rv == r)[rs.permutation((rv == r).sum())[:NSEQ]]); lev = [[] for _ in range(4)]; inc = [[] for _ in range(4)]
    for s in idx:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in ALLC]); zall = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in ALLC]).astype(np.float64)
        for bi in range(4):
            z = zall[:, bi * 11:(bi + 1) * 11]; P = ndtr(z) * 99.0; B = np.clip(np.floor(P), 0, 98).astype(int); n = (cum[B] + (P - B) * sl[B]) @ A[bi]
            lev[bi].append(n[::20]); dn = np.diff(n, axis=0); inc[bi].append(dn[(np.abs(dn) > 0).any(1)])
    for bi in range(4):
        l = np.concatenate(lev[bi]); d = np.concatenate(inc[bi]); med[r, bi] = np.median(l, 0); iqr[r, bi] = np.maximum(np.quantile(l, .75, 0) - np.quantile(l, .25, 0), 1e-9)
        mx = np.abs(d).max(1, keepdims=True)
        for k in range(11):
            v = np.abs(d[:, k]); v = v[v > 0.05 * mx[:, 0]]; dsc[r, bi, k] = np.median(v) if len(v) > 20 else np.median(mx)
        print(f'regime {r} block {bi}: level iqr', iqr[r, bi], '| increment scale', dsc[r, bi], '| iqr/dsc', np.round(iqr[r, bi] / dsc[r, bi], 1), flush=True)
torch.save(dict(L=torch.tensor(L), A=torch.tensor(A), med=torch.tensor(med), iqr=torch.tensor(iqr), dsc=torch.tensor(dsc)), '/workspace/cx/runs/qtd.pt'); print('saved runs/qtd.pt')
# are the four mixing matrices the same up to permutation / sign?
for b in (1, 2, 3):
    C = np.abs(A[0].T @ A[b]); print('block 0 vs', b, ': best |cos| per column of block 0:', np.round(C.max(1), 3))
