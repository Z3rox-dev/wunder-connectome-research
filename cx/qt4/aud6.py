"""Audit step 6 (corrected unit search): per regime x block, unit u = argmax share of non-zero source increments within 0.02u of a multiple (candidates: common small
single-source magnitudes / k, k=1..12; ties -> larger u).  Report the share on rows outside extreme bins and on rows touching an extreme bin.  usage: aud6.py R NSEQ"""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
d = torch.load('/workspace/cx/runs/qtd.pt'); L = d['L'].numpy(); A = d['A'].numpy(); sl = np.exp(L); cum = np.concatenate([np.zeros((4, 1)), np.cumsum(sl, 1)], 1)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); BL = (22, 33, 74, 85)
R = int(sys.argv[1]); NS = int(sys.argv[2]); seqs = np.flatnonzero(rv == R)[3::max(1, (rv == R).sum() // NS)][:NS]
for bi in range(4):
    Dn = []; De = []; S = []
    for s in seqs:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(BL[bi], BL[bi] + 11)]); zz = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(BL[bi], BL[bi] + 11)]).astype(np.float64)
        P = ndtr(zz) * 99.0; B = np.clip(np.floor(P), 0, 98).astype(int); n = (cum[R][B] + (P - B) * sl[R][B]) @ A[bi]
        dn = np.diff(n, axis=0); ch = (np.abs(dn) > 1e-6).any(1); ext = ((B == 0) | (B == 98)).any(1); e2 = ext[1:] | ext[:-1]
        Dn.append(dn[ch & ~e2]); De.append(dn[ch & e2])
    Dn = np.concatenate(Dn); De = np.concatenate(De); mx = np.abs(Dn).max(1); single = (np.abs(Dn) > 0.02 * mx[:, None]).sum(1) == 1
    sv = np.abs(Dn[single][np.abs(Dn[single]) > 0.02 * mx[single][:, None]]); vals, c = np.unique(np.round(sv, 4), return_counts=True); small = vals[np.argsort(-c)[:6]]
    vn = Dn[np.abs(Dn) > 1e-3 * mx[:, None]]; vn = vn[:200000]
    cands = np.unique(np.concatenate([small / k for k in range(1, 13)])); cands = cands[cands > 1e-3]
    share = np.array([np.mean(np.abs(vn / u - np.round(vn / u)) <= .02) for u in cands]); best = share.max(); u = cands[share >= best - .005].max()
    ve = De[np.abs(De) > 1e-3 * np.abs(De).max(1, keepdims=True)] if len(De) else np.array([0.0])
    se = np.mean(np.abs(ve / u - np.round(ve / u)) <= .02) if len(De) else np.nan
    print(f'r{R} b{bi} ({"i0" if bi < 2 else "i1"} {"bid" if bi % 2 == 0 else "ask"}): unit {u:.5f}  integer share (|.|<=.02u) non-extreme rows {best:.4f} (n {len(vn)}) | rows touching an extreme bin {se:.4f} (n {len(ve)}, {len(De) / (len(De) + len(Dn)):.3f} of change rows)', flush=True)
