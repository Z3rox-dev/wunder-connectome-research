import numpy as np, sys, torch, pyarrow.parquet as pq, collections
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
d = torch.load('/workspace/cx/runs/qtd.pt'); L = d['L'].numpy(); A = d['A'].numpy(); sl = np.exp(L); cum = np.concatenate([np.zeros((4, 1)), np.cumsum(sl, 1)], 1)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); R = int(sys.argv[1]); bi = int(sys.argv[2]); lo = (22, 33, 74, 85)[bi]
seqs = np.flatnonzero(rv == R)[2::60][:8]; Ds = []; Ns = []
for s in seqs:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(lo, lo + 11)]); zz = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(lo, lo + 11)]).astype(np.float64)
    P = ndtr(zz) * 99.0; B = np.clip(np.floor(P), 0, 98).astype(int); n = (cum[R][B] + (P - B) * sl[R][B]) @ A[bi]
    dn = np.diff(n, axis=0); ch = (np.abs(dn) > 1e-6).any(1); ext = ((B == 0) | (B == 98)).any(1); ok = ch & ~(ext[1:] | ext[:-1]); Ds.append(dn[ok]); Ns.append(n[1:][ok])
D = np.concatenate(Ds); Nn = np.concatenate(Ns); mx = np.abs(D).max(1); single = (np.abs(D) > 0.02 * mx[:, None]).sum(1) == 1; am = np.abs(D).argmax(1)
np.set_printoptions(linewidth=200, precision=4, suppress=True)
for k in range(11):
    v = D[single & (am == k), k]
    if len(v) < 30: continue
    vals, c = np.unique(np.round(v, 3), return_counts=True); o = np.argsort(-c)[:12]
    print(f'source {k}: n {len(v)}  most common increments:', list(zip(vals[o].tolist(), c[o].tolist())))
k = int(np.bincount(am[single]).argmax()); v = D[single & (am == k), k]; lv = Nn[single & (am == k), k]
print('source', k, 'level vs increment sample:'); print(np.c_[lv[:25], v[:25]])
