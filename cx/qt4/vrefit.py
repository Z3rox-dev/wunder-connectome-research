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
NS = int(sys.argv[1]); np.set_printoptions(linewidth=250, precision=4, suppress=True); t0 = time.time()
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
        grid = np.concatenate([np.arange(1, 5000, .5), np.arange(5000, 200000, 5.0)])
        sc = np.array([np.mean(np.abs((M0 + s_ * DX) - np.round(M0 + s_ * DX)).max(1) < .04) for s_ in grid]); j = sc.argmax()
        fine = grid[j] + np.arange(-6, 6, .005); sf = np.array([np.mean(np.abs((M0 + s_ * DX) - np.round(M0 + s_ * DX)).max(1) < .02) for s_ in fine]); best = fine[sf >= sf.max() - 1e-9].mean()
        sold = np.mean(np.abs((M0 + old * DX) - np.round(M0 + old * DX)).max(1) < .02)
        print(f'  r{R} {name}: tail transitions {len(M0)} | width old {old:.2f} (integer share {sold:.4f}) -> new {best:.2f} (share {sf.max():.4f}; 2nd best coarse {np.sort(sc)[-50]:.4f})', flush=True)
        if sf.max() > sold:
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
DAT = {R: load(R, NS, 5) for R in range(4)}; print('loaded', round(time.time() - t0), 's', flush=True)
C0 = np.zeros(4); REP = {}
for rnd in range(2):
    for R in range(4):
        TR = {sd: trans(DAT[R][sd]) for sd in (0, 1)}; s0 = share_inc(Q[R], TR)
        q = body_fit(Q[R], TR, (.2, .15, .1, .07, .05, .03, .02, .02) if rnd == 0 else (.05, .03, .02, .02), f'round{rnd} r{R} body')
        s1 = share_inc(q, TR); q = tail_fit(q, DAT[R], R); TRall = {sd: trans(DAT[R][sd], body=False) for sd in (0, 1)}; s2 = share_inc(q, TRall)
        Q[R] = q; print(f'round{rnd} r{R}: body integer share {s0:.4f} -> {s1:.4f}; all transitions (incl. tails) {s2:.4f}', flush=True)
    # Procrustes on all regimes' integer body increments (A shared by regimes and i0/i1)
    for sd in (0, 1):
        Mp = np.zeros((11, 11))
        for R in range(4):
            Pb, Pa = trans(DAT[R][sd]); dU = G(Q[R], Pa) - G(Q[R], Pb); K = dU @ A2[sd]; Kr = np.round(K); ok = np.abs(K - Kr).max(1) < .03; Mp += dU[ok].T @ Kr[ok]
        u_, s_, vt_ = np.linalg.svd(Mp); B = u_ @ vt_; print(f'round{rnd} side {sd}: Procrustes change of A {np.abs(B - A2[sd]).max():.2e}', flush=True); A2[sd] = B
for R in range(4):
    C0[R], sc = c0_fit(Q[R], DAT[R]); print(f'r{R}: c0 {C0[R]:.4f} | absolute levels integer (rows, |.|<=.02): {sc:.4f}', flush=True)
# fresh-sequence report: increments and levels, rows with / without extreme-bin columns, per block
REPORT = {}
for R in range(4):
    F = load(R, 12, 99)
    for j, (lo, sd) in enumerate(BL):
        P = np.concatenate(F[sd][j // 2::2]) if False else np.concatenate([F[sd][i] for i in range(len(F[sd])) if (i % 2) == (j // 2)])
        n = (G(Q[R], P) + C0[R]) @ A2[sd]; ext = ((P < 1) | (P > 98)).any(1); lv = np.abs(n - np.round(n)).max(1) < .02
        dn = np.diff(n, axis=0); ch = (np.abs(dn) > 1e-6).any(1); e2 = (ext[1:] | ext[:-1])[ch]; inc = np.abs(dn[ch] - np.round(dn[ch])).max(1) < .02
        REPORT[(R, j)] = dict(levels_body=float(lv[~ext].mean()), levels_ext=float(lv[ext].mean()) if ext.any() else None, inc_body=float(inc[~e2].mean()), inc_ext=float(inc[e2].mean()) if e2.any() else None, share_ext_rows=float(ext.mean()))
        r_ = REPORT[(R, j)]; print(f'FRESH r{R} block {j} ({"i0" if j < 2 else "i1"} {"bid" if sd == 0 else "ask"}): increments integer body {r_["inc_body"]:.4f} | extreme {r_["inc_ext"]} | levels integer body {r_["levels_body"]:.4f} | extreme {r_["levels_ext"]} | rows with extreme column {r_["share_ext_rows"]:.4f}', flush=True)
np.savez('/workspace/cx/qt4/vrefit_out.npz', Q=Q, C0=C0, A0=A2[0], A1=A2[1], UNIT=UNIT)
print('done', round(time.time() - t0), 's')
