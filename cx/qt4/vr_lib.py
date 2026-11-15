"""Refit of the exact VOLUME decode (11-10, workspace-65), output runs/qtd_v2.pt (runs/qtd.pt untouched).
Model: for regime r, side s (bid/ask, rotation shared by i0/i1), source vector  n = (G_r(p) + c0_r) @ A_s / unit_r  is INTEGER (levels and increments), p = Phi(z)*99,
G_r piecewise linear in p with knots q_r[0..99] (q_r[0] = 0 gauge, unit fixed to 1 after rescale).
Steps per regime: (1) body fit on transitions with all 11 columns of both rows in bins 1..98: snap increments to integers, monotone LS for the 97 inner slopes (tol .2 -> .02);
(2) the two extreme bins by a global 1-D scan of their width (rows with tail columns); (3) c0 by a 1-D scan on the integrality of absolute levels; (4) Procrustes refinement of A on all regimes; repeat once.
usage: vrefit.py NSEQ"""
import numpy as np, sys, torch, time, pyarrow.parquet as pq
from scipy.special import ndtr
from scipy.optimize import lsq_linear
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=250, precision=4, suppress=True); t0 = time.time()
d = torch.load('/workspace/cx/runs/qtd.pt'); L = d['L'].numpy(); A2 = [d['A'][0].numpy().copy(), d['A'][1].numpy().copy()]
UNIT = np.array([1.21875, 0.41962, 0.10597, 0.13767])
Q = np.stack([np.concatenate([[0], np.cumsum(np.exp(L[r]))]) / UNIT[r] for r in range(4)])      # knots in units of one lot
U_ = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U_[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); BL = ((22, 0), (33, 1), (74, 0), (85, 1)); KN = np.arange(100.0); KK = np.arange(99.0)[None]
def load(R, ns, seed):
    rs = np.random.RandomState(seed); seqs = np.flatnonzero(rv == R); seqs = seqs[rs.permutation(len(seqs))[:ns]]; out = {0: [], 1: []}
    for s in seqs:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(22, 44)] + [FEATURE_COLUMNS[c] for c in range(74, 96)])
        P = ndtr(np.column_stack([t[n_].to_numpy() for n_ in t.column_names]).astype(np.float64)) * 99
        for j, (lo, sd) in enumerate(BL): out[sd].append(P[:, 11 * j:11 * j + 11])
    return out
def G(q, P): return np.interp(P, KN, q)
def trans(Ps, body=True):
    PB = []; PA = []
    for p in Ps:
        ch = (p[1:] != p[:-1]).any(1)
        if body: ch &= (p[1:].min(1) >= 1) & (p[1:].max(1) <= 98) & (p[:-1].min(1) >= 1) & (p[:-1].max(1) <= 98)
        PB.append(p[:-1][ch]); PA.append(p[1:][ch])
    return np.concatenate(PB), np.concatenate(PA)
def decK(q, Pb, Pa, A): K = (G(q, Pa) - G(q, Pb)) @ A; Kr = np.round(K); return K, Kr, np.abs(K - Kr).max(1)
def body_fit(q, TR, tols, tag):
    rs = np.random.RandomState(0)
    for it, tol in enumerate(tols):
        M = np.zeros((99, 99)); rhs = np.zeros(99); nin = ntot = 0
        for sd in (0, 1):
            Pb, Pa = TR[sd]; K, Kr, dev = decK(q, Pb, Pa, A2[sd]); inl = (dev < tol) & (np.abs(Kr).sum(1) > 0); nin += inl.sum(); ntot += len(inl)
            idx = np.flatnonzero(inl); idx = idx[rs.permutation(len(idx))[:150000]]; Y = Kr[idx] @ A2[sd].T
            for j in range(11): Fj = np.clip(Pa[idx, j, None] - KK, 0, 1) - np.clip(Pb[idx, j, None] - KK, 0, 1); M += Fj.T @ Fj; rhs += Fj.T @ Y[:, j]
        vis = np.diag(M) > 1e-9 * np.diag(M).max(); vis[0] = vis[98] = False
        Mv = M[np.ix_(vis, vis)].copy(); Mv[np.diag_indices_from(Mv)] += 1e-10 * np.trace(Mv) / len(Mv)
        dq_old = np.diff(q); rhs_v = rhs[vis] - M[np.ix_(vis, ~vis)] @ dq_old[~vis]
        Lc = np.linalg.cholesky(Mv).T; r = lsq_linear(Lc, np.linalg.solve(Lc.T, rhs_v), bounds=(0, np.inf), method='trf', tol=1e-14, max_iter=500)
        dq = dq_old.copy(); dq[vis] = r.x; q = np.concatenate([[0], np.cumsum(dq)])
        print(f'  {tag} it{it} tol {tol}: snapped {nin / ntot:.4f} of {ntot} body transitions | bins fitted {vis.sum()}', flush=True)
    return q
def share_inc(q, TR, tol=.02):
    a = b = 0
    for sd in (0, 1): Pb, Pa = TR[sd]; K, Kr, dev = decK(q, Pb, Pa, A2[sd]); a += (dev < tol).sum(); b += len(dev)
    return a / max(b, 1)
def tail_fit(q, Ps, R):
    q = q.copy()
    for name, kn, sgn in (('bin0', 1, -1), ('bin98', 98, 1)):
        M0 = []; DX = []
        for sd in (0, 1):
            Pb, Pa = trans(Ps[sd], body=False)
            for P_ in (Pb, Pa): pass
            # increments between two rows: tail columns contribute (x_a - x_b) * width;  everything else from the body map
            lo_a = Pa < 1; hi_a = Pa > 98; lo_b = Pb < 1; hi_b = Pb > 98; msk = (lo_a | lo_b) if kn == 1 else (hi_a | hi_b); oth = (hi_a | hi_b) if kn == 1 else (lo_a | lo_b)
            sel = msk.any(1) & ~oth.any(1)
            if sel.sum() == 0: continue
            pa = np.where(msk[sel] & (lo_a[sel] if kn == 1 else hi_a[sel]), kn, Pa[sel]); pb = np.where(msk[sel] & (lo_b[sel] if kn == 1 else hi_b[sel]), kn, Pb[sel])
            xa = np.where(lo_a[sel] if kn == 1 else hi_a[sel], np.abs(Pa[sel] - kn), 0.0); xb = np.where(lo_b[sel] if kn == 1 else hi_b[sel], np.abs(Pb[sel] - kn), 0.0)
            M0.append((G(q, pa) - G(q, pb)) @ A2[sd]); DX.append(sgn * (xa - xb) @ A2[sd])
        if not M0: print(f'  r{R} {name}: no tail transitions'); continue
        M0 = np.concatenate(M0); DX = np.concatenate(DX); ii = np.random.RandomState(1).permutation(len(M0))[:60000]; M0 = M0[ii]; DX = DX[ii]
        old = (q[1] - q[0]) if kn == 1 else (q[99] - q[98])
        def shr(ws, M_, D_, tol):
            out = np.empty(len(ws))
            for i_, s_ in enumerate(ws): X_ = M_ + s_ * D_; out[i_] = np.mean(np.abs(X_ - np.round(X_)).max(1) < tol)
            return out
        Mc, Dc = M0[:4000], DX[:4000]; xmax = np.abs(Dc).max()
        # stage 1: window +-8% around the current width, step chosen so that the largest tail offset moves by < .2 lot per step
        step = max(.2 / max(xmax, 1e-9), old * 1e-7); ws = old + np.arange(-.08 * old, .08 * old, step)
        if len(ws) > 400000: ws = old + np.linspace(-.08 * old, .08 * old, 400000)
        sc = np.concatenate([shr(c_, Mc, Dc, .25) for c_ in np.array_split(ws, max(1, len(ws) // 5000))]); top = ws[np.argsort(-sc)[:20]]
        best = None
        for c_ in top:
            fine = c_ + np.arange(-2 * step, 2 * step, step / 200); sf_ = shr(fine, M0, DX, .02); j_ = sf_.argmax()
            if best is None or sf_[j_] > best[1]: best = (fine[sf_ >= sf_.max() - 1e-9].mean(), sf_[j_])
        best, sfm = best; sold = shr([old], M0, DX, .02)[0]; sf = np.array([sfm])
        print(f'  r{R} {name}: tail transitions {len(M0)} | width old {old:.2f} (integer share {sold:.4f}) -> best {best:.2f} (share {sfm:.4f}); coarse candidates {len(ws)}', flush=True)
        if sf.max() > max(sold, 0.5):
            if kn == 1: q = q - q[1] + best; q[0] = 0.0; q[1:] = q[1:] - q[1] + best
            else: q[99] = q[98] + best
    return q - q[0]
def c0_fit(q, Ps):
    S = []; W = []
    for sd in (0, 1):
        P = np.concatenate(Ps[sd])[::7]; P = P[(P.min(1) >= 0) & (P.max(1) <= 99)]; n = G(q, P) @ A2[sd]; T = A2[sd].sum(0)
        st, c = np.unique(np.round(n, 4), axis=0, return_counts=True); o = np.argsort(-c)[:3000]; S.append((st[o], c[o], T))
    def cost(x, tol):
        a = b = 0
        for st, c, T in S: m = st + x * T[None]; a += (c * (np.abs(m - np.round(m)).max(1) < tol)).sum(); b += c.sum()
        return a / b
    grid = np.arange(-3000, 3000, .01); best = max(((cost(x, .05), x) for x in grid[::10]), key=lambda t: t[0])[1]
    fine = best + np.arange(-.2, .2, 1e-4); sc = np.array([cost(x, .02) for x in fine]); c0 = fine[sc >= sc.max() - 1e-9].mean()
    return c0, sc.max()
