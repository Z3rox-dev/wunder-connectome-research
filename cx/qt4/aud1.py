"""Independent audit of runs/qtd.pt (exact volume decode) on float32 valid.parquet: n = G_r(p) @ A.
Per regime x block: share of non-zero source increments within 0.02 / 0.1 of an integer, share of LEVELS within 0.02 of an integer,
rows where at least one source increment is non-integer (and whether a column sits in an extreme bin), worst sequences.  usage: aud1.py STEP (every STEP-th sequence)"""
import numpy as np, sys, torch, pyarrow.parquet as pq, collections
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
d = torch.load('/workspace/cx/runs/qtd.pt'); L = d['L'].numpy(); A = d['A'].numpy()
sl = np.exp(L); cum = np.concatenate([np.zeros((4, 1)), np.cumsum(sl, 1)], 1)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
BLOCKS = ((22, 33), (33, 44), (74, 85), (85, 96)); ALLC = [c for a, b in BLOCKS for c in range(a, b)]; STEP = int(sys.argv[1])
acc = collections.defaultdict(lambda: np.zeros(8)); worst = []
for s in range(0, 1873, STEP):
    r = rv[s]; t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in ALLC]); zall = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in ALLC]).astype(np.float64)
    bad_seq = 0; ev_seq = 0
    for bi in range(4):
        z = zall[:, bi * 11:(bi + 1) * 11]; P = ndtr(z) * 99.0; B = np.clip(np.floor(P), 0, 98).astype(int); n = (cum[r][B] + (P - B) * sl[r][B]) @ A[bi]
        dn = np.diff(n, axis=0); ch = (np.abs(dn) > 1e-6).any(1); D = dn[ch]; nz = np.abs(D) > 0.05
        fr = np.abs(D - np.round(D)); ext = ((B[1:][ch] == 0) | (B[1:][ch] == 98) | (B[:-1][ch] == 0) | (B[:-1][ch] == 98)).any(1)
        rowbad = ((fr > 0.02) & nz).any(1)
        lv = np.abs(n - np.round(n))
        a = acc[(r, bi)]; a += [nz.sum(), ((fr <= 0.02) & nz).sum(), ((fr <= 0.1) & nz).sum(), len(D), rowbad.sum(), (rowbad & ext).sum(), ext.sum(), (lv <= 0.02).mean()]
        bad_seq += rowbad.sum(); ev_seq += len(D)
    worst.append((bad_seq / max(ev_seq, 1), s, r))
print('regime block | nonzero incr | int<=.02 | int<=.1 | change rows | rows with non-int incr (share) | of which extreme bin | extreme-bin rows share | levels int<=.02 (mean of seq)')
for (r, bi), a in sorted(acc.items()):
    print(f'r{r} b{bi} | {int(a[0]):9d} | {a[1]/a[0]:.4f} | {a[2]/a[0]:.4f} | {int(a[3]):8d} | {a[4]/a[3]:.4f} | {a[5]/max(a[4],1):.3f} | {a[6]/a[3]:.4f} | {a[7]/ (1873//STEP/4+1):.3f}')
worst.sort(reverse=True); print('worst sequences (share of change rows with non-integer increments, seq, regime):', [(round(w, 3), s, r) for w, s, r in worst[:12]])
print('median share per regime:', {r: round(float(np.median([w for w, s, q in worst if q == r])), 4) for r in range(4)})
