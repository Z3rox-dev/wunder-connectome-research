import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=250, precision=4, suppress=True); R = int(sys.argv[1])
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
g = np.load('qpx2b.npz'); q = g['q'][R]; A = [g['A0'], g['A1']]; nw = float(g['nw']); KN = np.arange(100.0); S = []
for s in np.flatnonzero(rv == R)[:40]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(11, 22)]); S.append(ndtr(np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(11, 22)]).astype(np.float64)) * 99)
st, c = np.unique(np.round(np.concatenate(S), 7), axis=0, return_counts=True); hi = st > 98 + 1e-9; sel = np.flatnonzero((hi.sum(1) == 1) & (st.min(1) >= 1)); sel = sel[np.argsort(-c[sel])[:16]]; print('dq 94..98:', np.diff(q)[94:].round(3), 'q[98]', q[98].round(3))
for i in sel:
    j = int(hi[i].argmax()); p = st[i].copy(); x = p[j] - 98; p[j] = 98; m0 = (np.interp(p, KN, q) / nw) @ A[1].T; a = A[1][:, j] / nw; i1 = np.abs(a).argmax(); n = np.arange(-3000, 3001); tt = (n - m0[i1]) / a[i1]; tt = tt[(tt > -50) & (tt < 20000)]; M = m0[None] + tt[:, None] * a[None]; cst = np.abs(M - np.round(M)).max(1); k = np.argsort(cst)[:2]
    print(f'n={c[i]:6d} col {j} x={x:.5f} | best t {tt[k[0]]:9.3f} cost {cst[k[0]]:.4f} (2nd {tt[k[1]]:9.3f} cost {cst[k[1]]:.3f}) | t/x {tt[k[0]] / x:9.1f} | m at best {np.round(M[k[0]]).astype(int)}')
