"""Price block: finish a regime whose tail states sit in bins the body states do not visit.  All states (clipped ones excluded): body states by rounding, tail states by nearest candidate book
(dense ladder from distance a, optional single gap, echo e) measured on the non-tail columns; then one monotone LS over ALL 99 bins (the extreme bins are ordinary linear bins).  usage: pxG11.py R NSEQ"""
import sys; RR = int(sys.argv[1]); NSEQ = sys.argv[2]; sys.argv = [sys.argv[0], NSEQ]
src = open('/workspace/cx/qt2/pxG8.py').read(); head = src.split('# (a) r2 / r3: anchors + state snapping')[0].replace("STS = {R: states(R, NS, 11) for R in range(4)}", "STS = {RR: states(RR, NS, 11)}")
exec(head); R = RR; ST = STS[R]; import os
Qall = np.load('/workspace/cx/qt2/qpx2c.npz' if os.path.exists('/workspace/cx/qt2/qpx2c.npz') else '/workspace/cx/qt2/qpx2b.npz')['q'].copy(); q = Qall[R].copy()
if R == 3:      # restart from the base-state anchors (dense spread-1 book)
    pa = []; ua = []
    for sd in (0, 1): st, c = ST[sd]; b = st[c.argmax()]; pa.append(b); ua.append(nw * (MB[sd] @ A[sd]))
    pa = np.concatenate(pa); ua = np.concatenate(ua); o = np.argsort(pa); sl = np.median(np.diff(ua[o]) / np.diff(pa[o])); q = np.interp(KN, pa[o], ua[o]); q[KN < pa[o][0]] = ua[o][0] - (pa[o][0] - KN[KN < pa[o][0]]) * sl; q[KN > pa[o][-1]] = ua[o][-1] + (KN[KN > pa[o][-1]] - pa[o][-1]) * sl
ORD = [np.argsort(-MB[sd][1:]) + 1 for sd in (0, 1)]
def cands(sd):
    rank = np.concatenate([[0], (-MB[sd][1:] - 1) / 2]); C = []
    for a in range(1, 14):
        for g_, h in [(99, 0)] + [(g_, h) for g_ in range(1, 10) for h in (1, 2, 3, 4)]:
            lv = -(a + 2 * rank + 2 * h * (rank >= g_))
            for e in range(-8, 9): m = lv.copy(); m[0] = e; C.append(m)
    return np.array(C)
CD = [cands(0), cands(1)]; UC = [nw * (CD[sd] @ A[sd]) for sd in (0, 1)]
for it, thr in enumerate((.35, .3, .25, .2, .15, .1, .05, .05)):
    rows = []; tg = []; wts = []; nb_ = nt_ = 0; tb = tt_ = 0
    for sd in (0, 1):
        st, c = ST[sd]; live = (st.min(1) > 1e-7) & (st.max(1) < 99 - 1e-7); st = st[live]; c = c[live]; b = body(st); u = np.interp(st, KN, q); m = (u / nw) @ A[sd].T; mr = np.round(m); dl = -mr[:, ORD[sd]]
        okb = b & (np.abs(m - mr).max(1) < (.3 if R != 3 else min(.45, thr + .1))) & (np.diff(dl, axis=1) >= 2).all(1) & (dl[:, 0] >= 1); rows.append(st[okb]); tg.append(nw * (mr[okb] @ A[sd])); wts.append(np.repeat(np.sqrt(np.minimum(c[okb], 2000.0))[:, None], 11, 1)); nb_ += c[okb].sum(); nt_ += c[b].sum()
        ti = np.flatnonzero(~b); top = ti[np.argsort(-c[ti])[:4000]]; msk = ((st[top] >= 1 - 1e-9) & (st[top] <= 98 + 1e-9)).astype(float); ut = u[top]
        d2 = (msk * ut ** 2).sum(1)[:, None] - 2 * (msk * ut) @ UC[sd].T + msk @ (UC[sd] ** 2).T; j = d2.argmin(1); r1 = np.sqrt(np.maximum(d2[np.arange(len(j)), j], 0) / msk.sum(1)) / nw; d2[np.arange(len(j)), j] = np.inf; r2 = np.sqrt(np.maximum(d2.min(1), 0) / msk.sum(1)) / nw
        okt = (r1 < thr) & (r2 > r1 + .12) & (msk.sum(1) >= 8); rows.append(st[top][okt]); tg.append(UC[sd][j[okt]]); wts.append(np.repeat(np.sqrt(np.minimum(c[top][okt], 2000.0))[:, None], 11, 1)); tb += c[top][okt].sum(); tt_ += c[ti].sum()
    Pv = np.concatenate(rows).ravel(); Y = np.concatenate(tg).ravel(); W = np.concatenate(wts).ravel(); X = np.concatenate([np.ones((len(Pv), 1)), np.clip(Pv[:, None] - KN[None, :99], 0, 1)], 1)
    vis = np.concatenate([[True], (X[:, 1:] ** 2).sum(0) > 1e-12]); r = lsq_linear(X[:, vis] * W[:, None], Y * W, bounds=(np.where(np.arange(vis.sum()) == 0, -np.inf, 0), np.inf), method='trf', tol=1e-13, max_iter=400)
    x = np.zeros(100); dq_old = np.diff(q); x[vis] = r.x; x[1:][~vis[1:]] = dq_old[~vis[1:]]; q = x[0] + np.concatenate([[0], np.cumsum(x[1:])]); res = np.abs(X[:, vis] @ r.x - Y) / nw
    print(f'  r{R} it{it} thr {thr}: body rows used {nb_ / nt_:.4f} | tail rows assigned {tb / max(tt_, 1):.4f} | fit residual 50/99/100% {np.quantile(res, [.5, .99, 1]).round(4)} | dq[0] {q[1] - q[0]:.1f} dq[98] {q[99] - q[98]:.1f}', flush=True)
Qall[R] = q; np.savez('/workspace/cx/qt2/qpx2c.npz', q=Qall, A0=A[0], A1=A[1], nw=nw)
a_, b_, c_ = share(q, states(R, 12, 99)); print(f'r{R} FRESH: side-rows with all 11 coordinates integer within .03: {a_:.4f} | body rows {b_:.4f} | rows with a column in the extreme bins {c_:.4f}')
