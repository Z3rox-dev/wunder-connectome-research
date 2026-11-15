"""Price block, r2 (and optionally r3): state snapping restarted with a wide rounding tolerance and a validity filter (level distances strictly increasing, all >= 1), then global tail scans.
usage: pxG10.py R NSEQ -> updates qt2/qpx2b.npz (copy of qpx2.npz with regime R replaced)"""
import sys; RR = int(sys.argv[1]); NSEQ = sys.argv[2]; sys.argv = [sys.argv[0], NSEQ]
src = open('/workspace/cx/qt2/pxG8.py').read(); head = src.split('# (a) r2 / r3: anchors + state snapping')[0].replace("STS = {R: states(R, NS, 11) for R in range(4)}", "STS = {RR: states(RR, NS, 11)}")
exec(head); import os
Q = np.load('/workspace/cx/qt2/qpx2.npz')['q'].copy(); ORD = [np.argsort(-MB[sd][1:]) + 1 for sd in (0, 1)]; R = RR; ST = STS[R]; q = Q[R].copy()
if os.path.exists('/workspace/cx/qt2/qpx2b.npz'): Qall = np.load('/workspace/cx/qt2/qpx2b.npz')['q'].copy()
else: Qall = Q.copy()
if R == 3:      # restart from the anchors
    pa = []; ua = []
    for sd in (0, 1): st, c = ST[sd]; b = st[c.argmax()]; pa.append(b); ua.append(nw * (MB[sd] @ A[sd]))
    pa = np.concatenate(pa); ua = np.concatenate(ua); o = np.argsort(pa); sl = np.median(np.diff(ua[o]) / np.diff(pa[o])); q = np.interp(KN, pa[o], ua[o]); q[KN < pa[o][0]] = ua[o][0] - (pa[o][0] - KN[KN < pa[o][0]]) * sl; q[KN > pa[o][-1]] = ua[o][-1] + (KN[KN > pa[o][-1]] - pa[o][-1]) * sl
for it, tol in enumerate((.499, .499, .45, .4, .3, .2, .1, .05, .03, .03)):
    rows = []; tg = []; wts = []; ns_ = 0; nt = 0
    for sd in (0, 1):
        st, c = ST[sd]; b = body(st); m = dec(q, st, sd); mr = np.round(m); dl = -mr[:, ORD[sd]]; valid = (np.diff(dl, axis=1) >= 2).all(1) & (dl[:, 0] >= 1) & (np.abs(mr[:, 0]) <= 12)
        ok = (np.abs(m - mr).max(1) < tol) & b & valid; ns_ += c[ok].sum(); nt += c[b].sum(); rows.append(st[ok]); tg.append(nw * (mr[ok] @ A[sd])); wts.append(np.repeat(np.sqrt(np.minimum(c[ok], 2000.0))[:, None], 11, 1))
    Pv = np.concatenate(rows).ravel(); Y = np.concatenate(tg).ravel(); W = np.concatenate(wts).ravel(); X = np.concatenate([np.ones((len(Pv), 1)), np.clip(Pv[:, None] - KN[None, :99], 0, 1)], 1)
    vis = np.concatenate([[True], (X[:, 1:] ** 2).sum(0) > 1e-9]); r = lsq_linear(X[:, vis] * W[:, None], Y * W, bounds=(np.where(np.arange(vis.sum()) == 0, -np.inf, 0), np.inf), method='trf', tol=1e-13, max_iter=300)
    x = np.zeros(100); dq_old = np.diff(q); x[vis] = r.x; x[1:][~vis[1:]] = dq_old[~vis[1:]]; q = x[0] + np.concatenate([[0], np.cumsum(x[1:])]); res = np.abs(X[:, vis] @ r.x - Y) / nw
    print(f'  r{R} it{it} tol {tol}: body rows snapped {ns_ / nt:.4f} | states {sum(len(x_) for x_ in rows)} | fit residual 50/99/100% {np.quantile(res, [.5, .99, 1]).round(4)} | bins fitted {vis[1:].sum()}', flush=True)
# tails: global scan of the two extreme-bin widths
for name, kn, sgn in (('bin0', 1, -1), ('bin98', 98, 1)):
    M0 = []; DX = []; Wt = []
    for sd in (0, 1):
        st, c = ST[sd]; lo = st < 1 - 1e-9; hi = st > 98 + 1e-9; msk = lo if kn == 1 else hi; oth = hi if kn == 1 else lo; sel = msk.any(1) & ~oth.any(1) & (st.min(1) > 1e-7) & (st.max(1) < 99 - 1e-7)
        p = np.where(msk[sel], kn, st[sel]); xx = np.where(msk[sel], np.abs(st[sel] - kn), 0.0); M0.append((np.interp(p, KN, q) / nw) @ A[sd].T); DX.append(sgn * (xx / nw) @ A[sd].T); Wt.append(c[sel])
    M0 = np.concatenate(M0); DX = np.concatenate(DX); Wt = np.concatenate(Wt).astype(float)
    if len(Wt) == 0: print(name, 'no tail states'); continue
    grid = np.concatenate([np.arange(1, 3000, .25), np.arange(3000, 40000, 1.0)]); sc = np.array([(Wt * (np.abs((M0 + s_ * DX) - np.round(M0 + s_ * DX)).max(1) < .04)).sum() for s_ in grid]) / Wt.sum(); j = sc.argmax()
    fine = grid[j] + np.arange(-2, 2, .01); sf = np.array([(Wt * (np.abs((M0 + s_ * DX) - np.round(M0 + s_ * DX)).max(1) < .02)).sum() for s_ in fine]) / Wt.sum(); best = fine[sf >= sf.max() - 1e-9].mean()
    print(f'r{R} {name}: tail states {len(Wt)} (rows {int(Wt.sum())}) | width {best:.2f} | tail rows integer {sf.max():.4f}')
    if sf.max() > .5:
        if kn == 1: q[0] = q[1] - best
        else: q[99] = q[98] + best
Qall[R] = q; np.savez('/workspace/cx/qt2/qpx2b.npz', q=Qall, A0=A[0], A1=A[1], nw=nw)
a_, b_, c_ = share(q, states(R, 12, 99)); print(f'r{R} FRESH: side-rows with all 11 coordinates integer within .03: {a_:.4f} | body rows {b_:.4f} | rows with a column in the extreme bins {c_:.4f}')
