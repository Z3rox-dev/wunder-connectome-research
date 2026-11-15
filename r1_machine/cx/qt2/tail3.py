"""Extreme bins of the price map by a GLOBAL 1-D scan of the bin width (states with tail columns in one extreme bin only, any number of them). usage: tail3.py R [write]"""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
R = int(sys.argv[1]); np.set_printoptions(linewidth=250, precision=4, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
g = np.load('qpx2.npz'); Q = g['q'].copy(); A = [g['A0'], g['A1']]; nw = float(g['nw']); KN = np.arange(100.0); q = Q[R].copy(); cols = list(range(22)) + list(range(52, 74)); S = [[], []]
for s in np.flatnonzero(rv == R)[:40]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); P = ndtr(np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols]).astype(np.float64)) * 99
    for i0 in (0, 22):
        for sd in (0, 1): S[sd].append(P[:, i0 + sd * 11:i0 + sd * 11 + 11])
ST = [np.unique(np.round(np.concatenate(S[sd]), 7), axis=0, return_counts=True) for sd in (0, 1)]
for name, kn, sgn in (('bin0', 1, -1), ('bin98', 98, 1)):
    M0 = []; DX = []; W = []
    for sd in (0, 1):
        st, c = ST[sd]; lo = st < 1 - 1e-9; hi = st > 98 + 1e-9; msk = lo if kn == 1 else hi; oth = hi if kn == 1 else lo; sel = msk.any(1) & ~oth.any(1) & (st.min(1) > 1e-7) & (st.max(1) < 99 - 1e-7)
        p = np.where(msk[sel], kn, st[sel]); x = np.where(msk[sel], np.abs(st[sel] - kn), 0.0); M0.append((np.interp(p, KN, q) / nw) @ A[sd].T); DX.append(sgn * (x / nw) @ A[sd].T); W.append(c[sel])
    M0 = np.concatenate(M0); DX = np.concatenate(DX); W = np.concatenate(W).astype(float)
    if len(W) == 0: print(name, 'no states'); continue
    grid = np.concatenate([np.arange(1, 3000, .25), np.arange(3000, 40000, 1.0)]); sc = np.array([(W * (np.abs((M0 + s_ * DX) - np.round(M0 + s_ * DX)).max(1) < .04)).sum() for s_ in grid]) / W.sum(); j = sc.argmax()
    fine = grid[j] + np.arange(-2, 2, .01); sf = np.array([(W * (np.abs((M0 + s_ * DX) - np.round(M0 + s_ * DX)).max(1) < .02)).sum() for s_ in fine]) / W.sum(); best = fine[sf >= sf.max() - 1e-9].mean()
    print(f'r{R} {name}: tail states {len(W)} (rows {int(W.sum())}) | best width {best:.2f}: weighted share of tail rows integer {sf.max():.4f} | runner-up share on the coarse grid {np.sort(sc)[-30]:.4f} | share with the old value: {(W * (np.abs((M0 + (q[1] - q[0] if kn == 1 else q[99] - q[98]) * DX) - np.round(M0 + (q[1] - q[0] if kn == 1 else q[99] - q[98]) * DX)).max(1) < .02)).sum() / W.sum():.4f}')
    if sf.max() > .5:
        if kn == 1: q[0] = q[1] - best
        else: q[99] = q[98] + best
tot = ok = 0
for sd in (0, 1): st, c = ST[sd]; m = (np.interp(st, KN, q) / nw) @ A[sd].T; good = np.abs(m - np.round(m)).max(1) < .03; tot += c.sum(); ok += c[good].sum()
print(f'r{R}: share of side-rows fully integer with the new tails: {ok / tot:.4f}')
if len(sys.argv) > 2: Q[R] = q; np.savez('qpx2b.npz' if not __import__('os').path.exists('qpx2b.npz') else 'qpx2b.npz', q=(np.load('qpx2b.npz')['q'] if __import__('os').path.exists('qpx2b.npz') else np.load('qpx2.npz')['q']) * 0 + np.where(np.arange(4)[:, None] == R, q[None], (np.load('qpx2b.npz')['q'] if __import__('os').path.exists('qpx2b.npz') else np.load('qpx2.npz')['q'])), A0=A[0], A1=A[1], nw=nw); print('written qpx2b.npz')
