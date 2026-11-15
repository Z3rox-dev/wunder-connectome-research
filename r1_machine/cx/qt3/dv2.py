"""dv block, stage 1b: per regime, top-2 comonotone chains per major sign pattern (families), in-cell pair equations
   log|dP_j| - log|dP_j0| = (a_jf - l_kj) - (a_j0f - l_kj0)   -> robust LS per regime for family directions a (gauge a_0f = 0) and bin log-slopes l (one gauge per side)."""
import numpy as np, sys, pickle
np.set_printoptions(linewidth=250, precision=4, suppress=True)
PAT = [(-1, -1, -1, -1), (1, 1, -1, 1), (1, 1, -1, -1), (-1, 1, 1, 1)]; KN = 8
def chain(X, w, rest):
    Y = np.abs(X - rest); o = np.lexsort((Y[:, 3], Y[:, 2], Y[:, 1], Y[:, 0])); Y = Y[o]; w = w[o]; n = len(Y); best = w.astype(float).copy(); prev = -np.ones(n, int)
    for i in range(1, n):
        ok = (Y[:i] < Y[i]).all(1)
        if ok.any():
            c = np.where(ok, best[:i], -1); k = int(c.argmax()); best[i] = w[i] + c[k]; prev[i] = k
    i = int(best.argmax()); idx = []
    while i >= 0: idx.append(i); i = prev[i]
    return o[np.array(idx[::-1])]
res = {}
for r in range(4):
    P = np.load(f'/workspace/cx/qt3/P_r{r}.npy'); dv = np.concatenate([P[:, 4:8], P[:, 12:16]]); rest = np.median(dv, 0)[0]
    nr = (np.abs(dv - rest) > 1e-6).any(1); X, cnt = np.unique(dv[nr], axis=0, return_counts=True); sg = np.sign(np.round(X - rest, 6)).astype(int)
    elo = int(np.ceil(X[X < rest].max())); ehi = int(np.floor(X[X > rest].min())); fams = []
    for s, pat in enumerate(PAT):
        m = (sg == np.array(pat)).all(1); Xs = X[m]; ws = cnt[m]; keep = np.argsort(-ws)[:5000]; Xs = Xs[keep]; ws = ws[keep]
        for rep in range(2):
            ci = chain(Xs, ws, rest); C = Xs[ci]; fams.append((s, rep, C, ws[ci], ws[ci].sum() / cnt[m].sum())); mk = np.ones(len(Xs), bool); mk[ci] = False; Xs = Xs[mk]; ws = ws[mk]
    # equations
    NB = 99; nf = len(fams); rows = []; rhs = []; meta = []
    for f, (s, rep, C, wc, cov) in enumerate(fams):
        B = np.clip(np.floor(C), 0, 98).astype(int)
        for off in range(1, KN + 1):
            if len(C) <= off: break
            same = B[:-off] == B[off:]; d = C[off:] - C[:-off]; ok = same & (np.abs(d) > 1e-5); use = ok.sum(1) >= 2
            for i in np.flatnonzero(use):
                js = np.flatnonzero(ok[i]); j0 = js[0]
                for j in js[1:]:
                    row = np.zeros(nf * 4 + NB); row[f * 4 + j] += 1; row[f * 4 + j0] -= 1; row[nf * 4 + B[i, j]] -= 1; row[nf * 4 + B[i, j0]] += 1
                    rows.append(row); rhs.append(np.log(abs(d[i, j])) - np.log(abs(d[i, j0]))); meta.append((f, B[i, j], B[i, j0]))
    Aeq = np.array(rows); y = np.array(rhs); meta = np.array(meta)
    used = np.zeros(NB, bool); used[np.unique(meta[:, 1:])] = True; lob = [k for k in range(NB) if used[k] and k < elo]; hib = [k for k in range(NB) if used[k] and k >= ehi]
    # gauges: a_0f = 0 for every family, l at the plateau-adjacent bin of each side = 0
    fix = [f * 4 for f in range(nf)] + [nf * 4 + (elo - 1), nf * 4 + ehi] + [nf * 4 + k for k in range(NB) if not used[k]]
    free = np.setdiff1d(np.arange(nf * 4 + NB), fix); w = np.ones(len(y))
    for it in range(8):
        th, *_ = np.linalg.lstsq(Aeq[:, free] * w[:, None], y * w, rcond=None); e = y - Aeq[:, free] @ th; w = (np.abs(e) < max(1e-3, 0)) * 1.0 if it >= 2 else (np.abs(e) < np.quantile(np.abs(e), .8) + 1e-3) * 1.0
    full = np.zeros(nf * 4 + NB); full[free] = th; a = full[:nf * 4].reshape(nf, 4); l = full[nf * 4:]; l[~used] = np.nan
    print(f'=== regime {r}: plateau [{elo},{ehi}], equations {len(y)}, |res|<1e-3: {np.mean(np.abs(e) < 1e-3):.3f}, <1e-4: {np.mean(np.abs(e) < 1e-4):.3f}, median |res| {np.median(np.abs(e)):.2e}; bins used low {lob[0]}..{lob[-1]} ({len(lob)}/{elo}), high {hib[0]}..{hib[-1]} ({len(hib)}/{99 - ehi})')
    for f, (s, rep, C, wc, cov) in enumerate(fams):
        mf = meta[:, 0] == f; print(f'   family {f} (pattern {PAT[s]}, chain {rep}): len {len(C)}, row share {cov:.3f}, eqs {mf.sum()}, ok {np.mean(np.abs(e[mf]) < 1e-3) if mf.any() else 0:.3f} | a_j - a_0: {a[f]} | first state {C[0].round(3)}')
    print('   l low side :', np.round(l[:elo], 3)); print('   l high side:', np.round(l[ehi:], 3))
    res[r] = dict(elo=elo, ehi=ehi, a=a, l=l, fams=[(s, rep, C, wc) for s, rep, C, wc, cov in fams], rest=rest)
pickle.dump(res, open('/workspace/cx/qt3/dv_stage1.pkl', 'wb'))
