"""r2 (or any regime) extreme bins of the price map: candidate search on rows with one tail column. usage: tail2.py R"""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
R = int(sys.argv[1]); np.set_printoptions(linewidth=250, precision=4, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
g = np.load('qpx2.npz'); Q = g['q']; A = [g['A0'], g['A1']]; nw = float(g['nw']); KN = np.arange(100.0); q = Q[R].copy(); cols = list(range(22)) + list(range(52, 74)); S = [[], []]
for s in np.flatnonzero(rv == R)[:40]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); P = ndtr(np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols]).astype(np.float64)) * 99
    for i0 in (0, 22):
        for sd in (0, 1): S[sd].append(P[:, i0 + sd * 11:i0 + sd * 11 + 11])
for sd in (0, 1):
    st, c = np.unique(np.round(np.concatenate(S[sd]), 7), axis=0, return_counts=True); lo = st < 1 - 1e-9; hi = st > 98 + 1e-9; print(f'side {sd}: distinct states {len(st)} | rows with a column in bin 0: {c[lo.any(1)].sum() / c.sum():.4f}, in bin 98: {c[hi.any(1)].sum() / c.sum():.4f} | exactly P=0: {c[(st <= 1e-7).any(1)].sum() / c.sum():.4f}, P=99: {c[(st >= 99 - 1e-7).any(1)].sum() / c.sum():.4f} | columns in bin 0: {np.flatnonzero(lo.any(0))}, bin 98: {np.flatnonzero(hi.any(0))}')
    for name, msk, kn, sgn in (('bin0', lo, 1, -1), ('bin98', hi, 98, 1)):
        sel = np.flatnonzero((msk.sum(1) == 1) & ((lo | hi).sum(1) == 1)); sel = sel[np.argsort(-c[sel])[:300]]; xs = []; ts = []; cs = []
        for i in sel:
            j = int(msk[i].argmax()); p = st[i].copy(); x = abs(p[j] - kn); p[j] = kn; m0 = (np.interp(p, KN, q) / nw) @ A[sd].T; a = A[sd][:, j] / nw * sgn; i1 = np.abs(a).argmax()
            n = np.arange(-40000, 40001); tt = (n - m0[i1]) / a[i1]; tt = tt[(tt >= 0) & (tt < 2e5)]; M = m0[None] + tt[:, None] * a[None]; cst = np.abs(M - np.round(M)).max(1); k_ = cst.argmin(); xs.append(x); ts.append(tt[k_]); cs.append(cst[k_])
        xs, ts, cs = map(np.array, (xs, ts, cs)); ok = cs < .03
        if ok.sum() < 3: print(f'   {name}: candidates {len(sel)}, decoded {ok.sum()} | best costs {np.sort(cs)[:5]} | P of the tail column: {np.sort(st[sel][msk[sel]])[:6]}'); continue
        s_ = np.median(ts[ok] / xs[ok]); print(f'   {name}: candidates {len(sel)}, decoded {ok.sum()} | width {s_:.2f} | relative deviation from linear, quantiles 50/90%: {np.quantile(np.abs(ts[ok] - s_ * xs[ok]) / np.maximum(ts[ok], 1), [.5, .9])} | t range {ts[ok].min():.1f}..{ts[ok].max():.1f}')
