"""Audit step 4: integrality of decoded volume increments restricted to (a) rows with all 11 columns of the block (both rows) outside the extreme bins, (b) of those, single-source events.
usage: aud4.py R NSEQ"""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
d = torch.load('/workspace/cx/runs/qtd.pt'); L = d['L'].numpy(); A = d['A'].numpy(); sl = np.exp(L); cum = np.concatenate([np.zeros((4, 1)), np.cumsum(sl, 1)], 1)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); BLOCKS = ((22, 33), (33, 44), (74, 85), (85, 96)); ALLC = [c for a, b in BLOCKS for c in range(a, b)]
R = int(sys.argv[1]); NS = int(sys.argv[2]); seqs = np.flatnonzero(rv == R)[2::max(1, (rv == R).sum() // NS)][:NS]
def coh_unit(v):
    a = np.abs(v); base = np.quantile(a, .02); cands = np.r_[np.linspace(base * 0.3, base * 1.5, 600), np.median(a) / np.arange(1, 30)]
    coh = np.array([np.abs(np.mean(np.exp(2j * np.pi * v / u))) for u in cands]); good = cands[coh >= .98 * coh.max()]; u = good.max(); return coh.max(), np.mean(np.abs(v / u - np.round(v / u)) <= .02), u
for bi in range(4):
    Da = []; Db = []; nall = 0; next_ = 0
    for s in seqs:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(BLOCKS[bi][0], BLOCKS[bi][1])]); zz = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(BLOCKS[bi][0], BLOCKS[bi][1])]).astype(np.float64)
        P = ndtr(zz) * 99.0; B = np.clip(np.floor(P), 0, 98).astype(int); n = (cum[R][B] + (P - B) * sl[R][B]) @ A[bi]
        dn = np.diff(n, axis=0); ch = (np.abs(dn) > 1e-6).any(1); ext = ((B == 0) | (B == 98)).any(1); ext2 = ext[1:] | ext[:-1]
        nall += ch.sum(); next_ += (ch & ext2).sum(); D = dn[ch & ~ext2]; Da.append(D)
        mx = np.abs(D).max(1, keepdims=True); single = (np.abs(D) > 0.02 * mx).sum(1) == 1; Db.append(D[single])
    Da = np.concatenate(Da); Db = np.concatenate(Db); ra = []; rb = []
    for k in range(11):
        v = Da[:, k]; v = v[np.abs(v) > 1e-3 * np.abs(Da).max(1)]
        if len(v) > 50: ra.append(coh_unit(v[:30000]))
        v = Db[:, k]; v = v[np.abs(v) > 1e-3 * np.abs(Db).max(1)]
        if len(v) > 50: rb.append(coh_unit(v[:30000]))
    ra = np.array(ra); rb = np.array(rb)
    print(f'r{R} b{bi}: change rows {nall}, with extreme-bin column {next_ / nall:.3f} | non-extreme rows: coh med {np.median(ra[:,0]):.3f} int.02 med {np.median(ra[:,1]):.3f} (min {ra[:,1].min():.3f}) | single-source: n {len(Db)} coh med {np.median(rb[:,0]) if len(rb) else np.nan:.3f} int.02 med {np.median(rb[:,1]) if len(rb) else np.nan:.3f} units {np.round(np.median(ra[:,2]),4)}', flush=True)
