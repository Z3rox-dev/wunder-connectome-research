"""Price block, step G9: r2/r3 maps by candidate assignment.  Each side state is matched to the nearest candidate book (dense levels from distance a, optional single gap, echo e), then monotone LS for the absolute knots.
Then the extreme bins and a check on fresh sequences.  usage: pxG9.py NSEQ -> qt2/qpx3.npz"""
import sys; NSEQ = sys.argv[1]
src = open('/workspace/cx/qt2/pxG8.py').read(); head = src.split('# (a) r2 / r3: anchors + state snapping')[0]; tailpart = '# (b) extreme bins' + src.split('# (b) extreme bins')[1]
head = head.replace("g = np.load('/workspace/cx/qt2/qpx.npz'); A = [g['A0'], g['A1']]; nw = float(g['nw']); Q = np.stack([g['c0'][R] + np.concatenate([[0], np.cumsum(g['dq'][R])]) for R in range(4)])", "g = np.load('/workspace/cx/qt2/qpx2.npz'); A = [g['A0'], g['A1']]; nw = float(g['nw']); Q = g['q'].copy()")
exec(head)
def cands(sd):
    rank = np.concatenate([[0], (-MB[sd][1:] - 1) / 2]); C = []
    for a in range(1, 12):
        for g_, h in [(99, 0)] + [(g_, h) for g_ in range(1, 10) for h in (1, 2, 3)]:
            lv = -(a + 2 * rank + 2 * h * (rank >= g_)); 
            for e in range(-8, 9): m = lv.copy(); m[0] = e; C.append(m)
    return np.array(C)
CD = [cands(0), cands(1)]; UC = [nw * (CD[sd] @ A[sd]) for sd in (0, 1)]
for R in (2, 3):
    ST = STS[R]; pa = []; ua = []
    for sd in (0, 1): st, c = ST[sd]; b = st[c.argmax()]; pa.append(b); ua.append(nw * (MB[sd] @ A[sd]))
    pa = np.concatenate(pa); ua = np.concatenate(ua); o = np.argsort(pa); sl = np.median(np.diff(ua[o]) / np.diff(pa[o])); q = np.interp(KN, pa[o], ua[o]); q[KN < pa[o][0]] = ua[o][0] - (pa[o][0] - KN[KN < pa[o][0]]) * sl; q[KN > pa[o][-1]] = ua[o][-1] + (KN[KN > pa[o][-1]] - pa[o][-1]) * sl
    for it, thr in enumerate((1.2, 1.0, .8, .6, .5, .4, .3, .2, .1, .05, .05, .05)):
        rows = []; tg = []; wts = []; ns_ = 0; nt = 0
        for sd in (0, 1):
            st, c = ST[sd]; b = body(st); st = st[b]; c = c[b]; top = np.argsort(-c)[:3000]; st = st[top]; c = c[top]; u = np.interp(st, KN, q); d2 = ((u ** 2).sum(1)[:, None] - 2 * u @ UC[sd].T + (UC[sd] ** 2).sum(1)[None]); j = d2.argmin(1); r1 = np.sqrt(np.maximum(d2[np.arange(len(j)), j], 0) / 11) / nw
            d2[np.arange(len(j)), j] = np.inf; r2 = np.sqrt(np.maximum(d2.min(1), 0) / 11) / nw; ok = (r1 < thr) & (r2 > 1.5 * r1 + .02); ns_ += c[ok].sum(); nt += c.sum(); rows.append(st[ok]); tg.append(UC[sd][j[ok]]); wts.append(np.repeat(np.sqrt(np.minimum(c[ok], 400.0))[:, None], 11, 1))
        Pv = np.concatenate(rows).ravel(); Y = np.concatenate(tg).ravel(); W = np.concatenate(wts).ravel(); X = np.concatenate([np.ones((len(Pv), 1)), np.clip(Pv[:, None] - KN[None, :99], 0, 1)], 1)
        vis = np.concatenate([[True], (X[:, 1:] ** 2).sum(0) > 1e-9]); r = lsq_linear(X[:, vis] * W[:, None], Y * W, bounds=(np.where(np.arange(vis.sum()) == 0, -np.inf, 0), np.inf), method='trf', tol=1e-13, max_iter=300)
        x = np.zeros(100); dq_old = np.diff(q); x[vis] = r.x; x[1:][~vis[1:]] = dq_old[~vis[1:]]; q = x[0] + np.concatenate([[0], np.cumsum(x[1:])]); res = np.abs(X[:, vis] @ r.x - Y) / nw
        print(f'  r{R} it{it} thr {thr}: body rows assigned {ns_ / nt:.4f} | distinct states used {sum(len(x_) for x_ in rows)} | fit residual quantiles 50/99/100% {np.quantile(res, [.5, .99, 1]).round(5)}', flush=True)
    Q[R] = q
src2 = tailpart.replace("np.savez('/workspace/cx/qt2/qpx2.npz'", "np.savez('/workspace/cx/qt2/qpx3.npz'"); exec(src2)
