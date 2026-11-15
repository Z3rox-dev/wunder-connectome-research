"""dv block, exact solve.  Model: g_r(P_j) = sum_s v_s A_js, single-source ladder states have integer v (v = 1, 2, 3, ... along the chain).
   Unknown knot values G^r[k] (0 on the zero plateau [elo, ehi]) and A (4x4, common to regimes).  The low side (negative u) and the high side decouple -> two homogeneous
   linear systems, each with a 1-dim null space; their relative scale is fixed afterwards by the orthogonality of A."""
import numpy as np, sys, pickle
np.set_printoptions(linewidth=250, precision=5, suppress=True)
S = pickle.load(open('/workspace/cx/qt3/dv_stage1.pkl', 'rb')); PAT = np.array([(-1, -1, -1, -1), (1, 1, -1, 1), (1, 1, -1, -1), (-1, 1, 1, 1)]); M0 = int(sys.argv[1]) if len(sys.argv) > 1 else 25
chains = {(r, s): S[r]['fams'][1 if (r, s) == (2, 0) else 2 * s][2] for r in range(4) for s in range(4)}; elo = [S[r]['elo'] for r in range(4)]; ehi = [S[r]['ehi'] for r in range(4)]
V = {k: np.full(len(c), -1, int) for k, c in chains.items()}
for k in V:
    if k != (2, 0): V[k][:M0] = np.arange(1, min(M0, len(V[k])) + 1)
def solve(side):
    """side 0 = low (negative entries), 1 = high.  unknowns: knots per regime (low: 0..elo-1, high: ehi+1..99) then the 16 A entries (only those of this side get equations)."""
    off = np.cumsum([0] + [(elo[r] if side == 0 else 99 - ehi[r]) for r in range(4)]); nG = off[-1]; rows = []; info = []
    for (r, s), C in chains.items():
        v = V[(r, s)]; ii = np.flatnonzero(v > 0)
        for j in range(4):
            if (PAT[s, j] > 0) != (side == 1): continue
            P = C[ii, j]; k = np.clip(np.floor(P), 0, 98).astype(int); f = P - k
            for n in range(len(ii)):
                row = np.zeros(nG + 16)
                for kk, wt in ((k[n], 1 - f[n]), (k[n] + 1, f[n])):
                    if side == 0 and kk < elo[r]: row[off[r] + kk] += wt
                    if side == 1 and kk > ehi[r]: row[off[r] + kk - ehi[r] - 1] += wt
                row[nG + j * 4 + s] = -v[ii[n]]; rows.append(row); info.append((r, s, j, ii[n]))
    Aeq = np.array(rows); used = np.abs(Aeq).sum(0) > 0; U_, sv, Vt = np.linalg.svd(Aeq[:, used], full_matrices=False); th = np.zeros(nG + 16); th[used] = Vt[-1]
    res = Aeq @ th; G = []
    for r in range(4):
        g = np.full(100, np.nan); g[elo[r]:ehi[r] + 1] = 0
        if side == 0: g[:elo[r]] = np.where(used[off[r]:off[r + 1]], th[off[r]:off[r + 1]], np.nan)
        else: g[ehi[r] + 1:] = np.where(used[off[r]:off[r + 1]], th[off[r]:off[r + 1]], np.nan)
        G.append(g)
    return G, th[nG:].reshape(4, 4), sv[-3:], res, np.array(info), len(rows)
def gfun(G, P):
    k = np.clip(np.floor(P), 0, 98).astype(int); f = P - k; return (1 - f) * G[k] + f * G[k + 1]
for it in range(300):
    out = [solve(0), solve(1)]; nass = sum((v > 0).sum() for v in V.values()); new = 0
    for sd in (0, 1):
        G, A, sv, res, info, n = out[sd]; sc = np.abs(A).max()
        if it % 10 == 0 or it < 3: print(f'iter {it} side {sd}: equations {n}, smallest singular values {sv}, max |res|/scale {np.abs(res).max() / sc:.2e}, assigned states {nass}', flush=True)
    # extend: predict v for unassigned chain states from columns in solved bins (tolerance scaled by the local slope), drop assigned states that no longer fit
    for (r, s), C in chains.items():
        v = V[(r, s)]; est = np.full((len(C), 4), np.nan); tol = np.full((len(C), 4), np.nan)
        for j in range(4):
            sd = int(PAT[s, j] > 0); G, A = out[sd][0][r], out[sd][1]; k = np.clip(np.floor(C[:, j]), 0, 98).astype(int); est[:, j] = gfun(G, C[:, j]) / A[j, s]; tol[:, j] = 0.003 + 2e-5 * np.abs((G[k + 1] - G[k]) / A[j, s])
        ok = np.isfinite(est) & np.isfinite(tol)
        with np.errstate(invalid='ignore', all='ignore'):
            jb = np.where(ok, tol, np.inf).argmin(1); rnd = np.round(est[np.arange(len(C)), jb]); dev = np.where(ok, np.abs(est - rnd[:, None]) / tol, 0).max(1)
        good = ok.any(1) & (dev < 1) & (rnd >= 1) & (np.where(ok, tol, np.inf).min(1) < 0.2)
        add = good & (v < 0); v[add] = rnd[add].astype(int); new += add.sum()
        bad = (v > 0) & ok.any(1) & ((dev > 3) | (rnd != v)); v[bad] = -1; new += bad.sum() * 0
    if new == 0: break
print(f'converged after {it} iterations; assigned {sum((v > 0).sum() for v in V.values())} of {sum(len(v) for v in V.values())} chain states')
(Gl, Al, svl, resl, infl, nl), (Gh, Ah, svh, resh, infh, nh) = out
if Gl[0][0] > 0: Gl = [-g for g in Gl]; Al = -Al
if Gh[0][99] < 0: Gh = [-g for g in Gh]; Ah = -Ah
print('low side : equations', nl, 'singular values (last 3)', svl, '| rms res / scale', np.sqrt((resl ** 2).mean()) / np.abs(Al).max()); print('high side: equations', nh, 'singular values (last 3)', svh, '| rms res / scale', np.sqrt((resh ** 2).mean()) / np.abs(Ah).max())
# relative scale from orthogonality
best = None
for lr in np.linspace(-6, 6, 240001):
    A = Al + np.exp(lr) * Ah; Gm = A.T @ A; d = np.sqrt(np.diag(Gm)); C_ = Gm / d[:, None] / d[None]; e = np.abs(C_[np.triu_indices(4, 1)]).max()
    if best is None or e < best[0]: best = (e, lr)
e, lr = best; A = Al + np.exp(lr) * Ah; Gm = A.T @ A; nrm = np.sqrt(np.diag(Gm)); print('relative scale exp(%.5f); max |cos| between columns of A: %.2e; column norms (ratio to first): %s' % (lr, e, nrm / nrm[0]))
print('cosine matrix\n', Gm / nrm[:, None] / nrm[None]); sc = nrm.mean(); A = A / sc; print('A (columns = sources, unit: 1 lot of the ladder)\n', A, '\nA^T A\n', A.T @ A, '\nA A^T\n', A @ A.T)
G = [np.where(np.arange(100) <= elo[r], Gl[r], np.exp(lr) * Gh[r]) / sc for r in range(4)]
for r in range(4): print(f'regime {r}: plateau [{elo[r]},{ehi[r]}] knots low', np.round(G[r][:elo[r] + 1], 3), '\n          knots high', np.round(G[r][ehi[r]:], 3))
pickle.dump(dict(G=G, A=A, elo=elo, ehi=ehi, V=V), open('/workspace/cx/qt3/dv_exact.pkl', 'wb'))
