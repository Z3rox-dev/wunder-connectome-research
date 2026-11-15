"""Step B: with the exact per-regime quantile map, increments du = sl_r[b] * dp are an exact linear image of integer vectors: du = A dn.  Look at the exact direction clusters."""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
from collections import Counter
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=250, precision=4, suppress=True)
REG = int(sys.argv[1]); BLK = int(sys.argv[2]); NSEQ = int(sys.argv[3]); a, b = ((22, 33), (33, 44), (74, 85), (85, 96))[BLK]
L = np.load('/workspace/cx/qt/Lreg.npy')[REG]; sl = np.exp(L)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
rs = np.random.RandomState(1); idx = np.sort(np.flatnonzero(rv == REG)[rs.permutation((rv == REG).sum())[:NSEQ]])
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); D = []
for s in idx:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(a, b)]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(a, b)]).astype(np.float64)
    P = ndtr(z) * 99.0; B = np.clip(np.floor(P), 0, 98).astype(int); dP = P[1:] - P[:-1]; ev = (B[1:] == B[:-1]).all(1) & (dP != 0).any(1) & ((B[1:] >= 1) & (B[1:] <= 97)).all(1)
    D.append(dP[ev] * sl[B[1:][ev]])
d = np.concatenate(D); n = len(d); print('regime', REG, 'block', (a, b), 'in-bin body events', n)
nrm = np.linalg.norm(d, axis=1); u = d / nrm[:, None]; am = np.argmax(np.abs(u), 1); sg = np.sign(u[np.arange(n), am]); u = u * sg[:, None]
key = np.round(u / 2e-5).astype(np.int64); _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); o = np.argsort(cnt)[::-1]
print('distinct directions (2e-5 grid):', len(cnt), '| top counts:', cnt[o[:16]], '| coverage top 11: %.3f, top 30: %.3f' % (cnt[o[:11]].sum() / n, cnt[o[:30]].sum() / n))
top = []
for k in o[:16]:
    m = inv == k; v = u[m].mean(0); mag = nrm[m]; q = np.round(np.log(mag) / 1e-4).astype(int); c = Counter(q).most_common(4); base = np.exp(min(x for x, _ in c[:4]) * 1e-4)
    mult = mag / np.exp(c[0][0] * 1e-4); top.append(v)
    print('  n %6d dir' % cnt[k], np.round(v, 3), '| |du| modes', [round(float(np.exp(x * 1e-4)), 4) for x, _ in c], '| ratio to top mode: within 1e-3 of k/1..k/6 %.3f' % np.mean([min(abs(mm * q_ - round(mm * q_)) for q_ in (1, 2, 3, 4, 5, 6)) < 1e-3 for mm in mult[:2000]]))
T = np.array(top[:11]).T; print('singular values of the top-11 direction matrix:', np.round(np.linalg.svd(T, compute_uv=False), 4)); np.save(f'/workspace/cx/qt/top_r{REG}_b{BLK}.npy', np.array(top))
