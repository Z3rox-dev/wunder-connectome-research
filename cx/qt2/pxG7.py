"""Price block, step G7: lattice snapping with ALL transitions.  Every increment of a side is nw * K @ A with K integer (11 coords).  Iterate: decode K with the current map -> keep transitions whose K is
integer within tol -> monotone LS for the 99 slopes -> repeat.  Then the additive constant c0 (base state integer) and the share of rows whose 22 decoded coordinates are integers.
usage: pxG7.py NSEQ -> qt2/qpx.npz (dq (4,99), c0 (4), A0, A1, nw)"""
import numpy as np, sys, pyarrow.parquet as pq, time
from scipy.special import ndtr
from scipy.optimize import lsq_linear
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
NS = int(sys.argv[1]); np.set_printoptions(linewidth=250, precision=3, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); cols = list(range(22)) + list(range(52, 74)); KK = np.arange(99.0)[None]
g = np.load('/workspace/cx/qt2/G3.npz'); DQ = g['dq'].copy(); w = g['w']; a = np.load('/workspace/cx/qt2/A_px.npz'); A0, A1, nw = a['A0'].copy(), a['A1'].copy(), float(np.sqrt((w[:11] ** 2).sum()))
A0[0] = w[:11] / nw * np.sign(A0[0] @ w[:11]); A1[0] = w[11:] / nw * np.sign(A1[0] @ w[11:])
def Gq(dq, P): return np.interp(P, np.arange(100.0), np.concatenate([[0], np.cumsum(dq)]))
def loadP(R, ns, seed):
    rs = np.random.RandomState(seed); seqs = np.flatnonzero(rv == R); seqs = seqs[rs.permutation(len(seqs))[:ns]]; out = []
    for s in seqs:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols]).astype(np.float64); P = ndtr(z) * 99; out += [P[:, :22], P[:, 22:]]
    return out
def trans(Ps, lo, hi):
    PB = []; PA = []
    for p in Ps:
        ch = (p[1:] != p[:-1]).any(1) & (p[1:].min(1) >= lo) & (p[1:].max(1) <= hi) & (p[:-1].min(1) >= lo) & (p[:-1].max(1) <= hi); PB.append(p[:-1][ch]); PA.append(p[1:][ch])
    return np.concatenate(PB), np.concatenate(PA)
def decK(dq, Pb, Pa):
    dU = (Gq(dq, Pa) - Gq(dq, Pb)) / nw; K = np.concatenate([dU[:, :11] @ A0.T, dU[:, 11:] @ A1.T], 1); Kr = np.round(K); return K, Kr, np.abs(K - Kr).max(1)
def fit(dq, Pb, Pa, tols, tag, nmax=250000, verbose=True):
    rs = np.random.RandomState(0)
    for it, tol in enumerate(tols):
        K, Kr, dev = decK(dq, Pb, Pa); inl = (dev < tol) & (np.abs(Kr).sum(1) > 0)
        if verbose: print(f'  {tag} it{it} tol {tol}: transitions snapped {inl.mean():.4f} of {len(inl)} | deviation quantiles 50/90/99% of the snapped {np.quantile(dev[inl], [.5, .9, .99]).round(5)} | plateaus {(dq < 1e-6).sum()}', flush=True)
        idx = np.flatnonzero(inl); idx = idx[rs.permutation(len(idx))[:nmax]]; Y = nw * np.concatenate([Kr[idx, :11] @ A0, Kr[idx, 11:] @ A1], 1); M = np.zeros((99, 99)); rhs = np.zeros(99)
        for j in range(22): Fj = np.clip(Pa[idx, j, None] - KK, 0, 1) - np.clip(Pb[idx, j, None] - KK, 0, 1); M += Fj.T @ Fj; rhs += Fj.T @ Y[:, j]
        vis = np.diag(M) > 1e-9 * np.diag(M).max(); M[np.arange(99), np.arange(99)] += 1e-10 * np.trace(M) / 99; L = np.linalg.cholesky(M).T; r = lsq_linear(L, np.linalg.solve(L.T, rhs), bounds=(0, np.inf), method='trf', tol=1e-14, max_iter=500); dq = np.where(vis, r.x, dq)
    K, Kr, dev = decK(dq, Pb, Pa); return dq, dev, vis
# refine the rotations by orthogonal Procrustes on exact integer increments of r0 + r1
Ps = {R: loadP(R, NS, 7) for R in range(4)}; M0 = np.zeros((11, 11)); M1 = np.zeros((11, 11))
for R in (0, 1):
    Pb, Pa = trans(Ps[R], 1 - 1e-9, 98 + 1e-9); K, Kr, dev = decK(DQ[R], Pb, Pa); inl = dev < .03; dU = (Gq(DQ[R], Pa) - Gq(DQ[R], Pb))[inl] / nw; M0 += Kr[inl, :11].T @ dU[:, :11]; M1 += Kr[inl, 11:].T @ dU[:, 11:]; print(f'r{R}: transitions {len(inl)}, integer within .03: {inl.mean():.4f}')
for M_, A_ in ((M0, A0), (M1, A1)):
    u_, s_, vt_ = np.linalg.svd(M_); B = u_ @ vt_; print('   Procrustes: max change of the basis', np.abs(B - A_).max().round(5), '| singular-value spread (scale check)', (s_ / np.diag(M_ @ B.T)).round(5)[:3]); A_[:] = B
T = np.concatenate([A0.sum(1), A1.sum(1)]) / nw; C0 = np.zeros(4); t0 = time.time()
for R in range(4):
    Pb, Pa = trans(Ps[R], 1 - 1e-9, 98 + 1e-9); dq, dev, vis = fit(DQ[R], Pb, Pa, (.2, .15, .1, .07, .05, .03, .02, .02), f'r{R} body'); print(f'r{R} body: final share of transitions integer within .02: {np.mean(dev < .02):.4f} | bins fitted {vis.sum()}')
    Pb, Pa = trans(Ps[R], 1e-7, 99 - 1e-7); dq, dev, vis = fit(dq, Pb, Pa, (.05, .03, .02, .02), f'r{R} +tails', verbose=False); print(f'r{R} with the extreme bins: share integer within .02: {np.mean(dev < .02):.4f} of {len(dev)} | dq[0], dq[98] = {dq[0]:.3f}, {dq[98]:.3f} (median body slope {np.median(dq[dq > 1e-6]):.3f})')
    DQ[R] = dq; P = np.concatenate(Ps[R][:16]); u = Gq(dq, P) / nw; m = np.concatenate([u[:, :11] @ A0.T, u[:, 11:] @ A1.T], 1); st, c = np.unique(np.round(m, 3), axis=0, return_counts=True); o = np.argsort(-c)[:40]; S = st[o]; wt = c[o] / c[o].sum()
    grid = np.arange(-600, 600, 2e-3); cost = np.concatenate([((np.abs((S[None] + gg[:, None, None] * T[None, None]) - np.round(S[None] + gg[:, None, None] * T[None, None])).max(-1)) * wt[None]).sum(1) for gg in np.array_split(grid, 60)])
    j = cost.argmin(); c0 = grid[j]; cc = c0 + np.arange(-3e-3, 3e-3, 2e-5); c2 = np.array([((np.abs((S + x * T[None]) - np.round(S + x * T[None])).max(-1)) * wt).sum() for x in cc]); c0 = cc[c2.argmin()]; C0[R] = c0
    X = m + c0 * T[None]; fr = np.abs(X - np.round(X)).max(1); inside = (P.min(1) > 1e-7) & (P.max(1) < 99 - 1e-7); b = S[0] + c0 * T
    print(f'r{R}: c0 {c0:.4f} (cost {c2.min():.4f}) | rows with all 22 coordinates integer within .03: {np.mean(fr < .03):.4f} (rows not clipped: {np.mean(fr[inside] < .03):.4f}; clipped rows {1 - inside.mean():.4f})\n   base bid {b[:11].round(2)}\n   base ask {b[11:].round(2)}', flush=True)
np.savez('/workspace/cx/qt2/qpx.npz', dq=DQ, c0=C0, A0=A0, A1=A1, nw=nw); print('saved qpx.npz', round(time.time() - t0), 's')
