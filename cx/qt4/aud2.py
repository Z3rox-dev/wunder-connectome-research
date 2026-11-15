"""Audit step 2: per (regime, block, source) find the base unit u maximising the lattice coherence |mean exp(2 pi i D/u)| of the non-zero source increments D,
then report the share of increments within 0.02u / 0.05u of a multiple, and the same for 1-source events only (single changed source).  usage: aud2.py STEP"""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
d = torch.load('/workspace/cx/runs/qtd.pt'); L = d['L'].numpy(); A = d['A'].numpy(); sl = np.exp(L); cum = np.concatenate([np.zeros((4, 1)), np.cumsum(sl, 1)], 1)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); BLOCKS = ((22, 33), (33, 44), (74, 85), (85, 96)); ALLC = [c for a, b in BLOCKS for c in range(a, b)]
STEP = int(sys.argv[1]); DD = {(r, b): [] for r in range(4) for b in range(4)}; NB = {(r, b): [] for r in range(4) for b in range(4)}
for s in range(1, 1873, STEP):
    r = rv[s]; t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in ALLC]); zall = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in ALLC]).astype(np.float64)
    for bi in range(4):
        z = zall[:, bi * 11:(bi + 1) * 11]; P = ndtr(z) * 99.0; B = np.clip(np.floor(P), 0, 98).astype(int); n = (cum[r][B] + (P - B) * sl[r][B]) @ A[bi]
        dn = np.diff(n, axis=0); ch = (np.abs(dn) > 1e-6).any(1); DD[(r, bi)].append(dn[ch])
for (r, bi), lst in sorted(DD.items()):
    D = np.concatenate(lst); mx = np.abs(D).max(1, keepdims=True); out = []
    for k in range(11):
        v = D[:, k]; v = v[np.abs(v) > 1e-3 * mx[:, 0]]
        if len(v) < 50: out.append('   -   '); continue
        a = np.abs(v); base = np.quantile(a, .02); cands = np.r_[np.linspace(base * 0.3, base * 1.5, 1500), np.median(a) / np.arange(1, 40)]
        coh = np.array([np.abs(np.mean(np.exp(2j * np.pi * v / u))) for u in cands]); u = cands[coh.argmax()]
        # refine: largest unit with coherence >= .98 * best (avoid sub-multiples)
        good = cands[coh >= .98 * coh.max()]; u = good.max(); fr = np.abs(v / u - np.round(v / u))
        out.append(f'u={u:.4g} c={coh.max():.3f} i02={np.mean(fr <= .02):.3f}')
    print(f'r{r} b{bi}: ' + ' | '.join(out), flush=True)
