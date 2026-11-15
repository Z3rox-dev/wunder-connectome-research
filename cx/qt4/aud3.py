"""Audit step 3: for data regime R and block b, decode with the quantile map L[m] of each m in 0..3 (rotation A[b] as in qtd.pt);
report per m the median lattice coherence over sources and share of increments within .02 of the best unit.  usage: aud3.py R NSEQ"""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
d = torch.load('/workspace/cx/runs/qtd.pt'); L = d['L'].numpy(); A = d['A'].numpy(); sl = np.exp(L); cum = np.concatenate([np.zeros((4, 1)), np.cumsum(sl, 1)], 1)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); BLOCKS = ((22, 33), (33, 44), (74, 85), (85, 96)); ALLC = [c for a, b in BLOCKS for c in range(a, b)]
R = int(sys.argv[1]); NS = int(sys.argv[2]); seqs = np.flatnonzero(rv == R)[1::max(1, (rv == R).sum() // NS)][:NS]
Z = []
for s in seqs:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in ALLC]); Z.append(np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in ALLC]).astype(np.float64))
def coh_unit(v):
    a = np.abs(v); base = np.quantile(a, .02); cands = np.r_[np.linspace(base * 0.3, base * 1.5, 600), np.median(a) / np.arange(1, 30)]
    coh = np.array([np.abs(np.mean(np.exp(2j * np.pi * v / u))) for u in cands]); good = cands[coh >= .98 * coh.max()]; u = good.max(); fr = np.abs(v / u - np.round(v / u))
    return coh.max(), np.mean(fr <= .02), u
for bi in range(4):
    row = []
    for m in range(4):
        D = []
        for z in Z:
            zz = z[:, bi * 11:(bi + 1) * 11]; P = ndtr(zz) * 99.0; B = np.clip(np.floor(P), 0, 98).astype(int); n = (cum[m][B] + (P - B) * sl[m][B]) @ A[bi]
            dn = np.diff(n, axis=0); D.append(dn[(np.abs(dn) > 1e-6).any(1)][:20000])
        D = np.concatenate(D); mx = np.abs(D).max(1); res = []
        for k in range(11):
            v = D[:, k]; v = v[np.abs(v) > 1e-3 * mx]
            if len(v) > 50: res.append(coh_unit(v[:30000]))
        res = np.array(res); row.append(f'map r{m}: coh med {np.median(res[:,0]):.3f} int.02 med {np.median(res[:,1]):.3f} unit {np.median(res[:,2]):.4g}')
    print(f'data r{R} block {bi} ({"i0" if bi < 2 else "i1"} {"bid" if bi % 2 == 0 else "ask"}): ' + ' || '.join(row), flush=True)
