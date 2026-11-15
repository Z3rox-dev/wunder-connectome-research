"""Bid/ask symmetry without models (fp16 train vs fp16 valid, same decoders).  Per regime and instrument:
(a) mean log2 volume per rank, bid - ask; (b) trade rate and mean size, buy (X1, ask side) vs sell (X2, bid side); (c) E[t0 | imb bin q, spread] - E[t1 | bin -q, spread] (i0, ticks);
(d) best-level volume change rate bid vs ask; mid moves up vs down (sign of the price echo on rows where it is non-zero)."""
import numpy as np, sys, torch
from scipy.special import ndtr
sys.path.insert(0, '/workspace/cx/qt3'); import decode_trade as DT
KN = np.arange(100.0); UN = np.array([.125, .241, .469, .657])
v4 = torch.load('/workspace/cx/runs/qtd_v4.pt', weights_only=False); L = v4['L'].numpy(); AV = v4['A'].numpy(); C0 = v4['c0'].numpy(); RK = v4['rank'].numpy(); SG = v4['sign'].numpy()
QV = np.stack([np.concatenate([[0], np.cumsum(np.exp(L[r]))]) + C0[r] for r in range(4)])
px = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); QP = np.asarray(px['q']); AP = [np.asarray(px['A0']), np.asarray(px['A1'])]; NW = float(px['nw'])
NS = int(sys.argv[1]); BINS = np.array([-1.01, -.6, -.2, .2, .6, 1.01])
for nm in ('train', 'valid'):
    X_ = np.load(f'/workspace/cx/data/{nm}_x.npy', mmap_mode='r'); Y_ = np.load(f'/workspace/cx/data/{nm}_y.npy', mmap_mode='r'); un = np.load(f'/workspace/cx/data/{nm}_unit.npy'); rg = np.argmin(np.abs(un[:, None] - UN[None]), 1)
    for r in range(4):
        idx = np.flatnonzero(rg == r); idx = idx[np.linspace(0, len(idx) - 1, min(NS, len(idx))).astype(int)]
        acc = {ins: dict(lvb=[], lva=[], buy=[], sell=[], chb=[], cha=[], up=0, dn=0) for ins in (0, 1)}; C = {}
        for s in idx:
            X = np.asarray(X_[s, 99::2], np.float64); P = ndtr(X) * 99; y = np.asarray(Y_[s, 99::2], np.float64) / un[s]
            for ins, o in ((0, 0), (1, 52)):
                vb = np.round(SG[0][RK[0]][None] * (np.interp(P[:, o + 22:o + 33], KN, QV[r]) @ AV[0 + 2 * ins])[:, RK[0]]); va = np.round(SG[1][RK[1]][None] * (np.interp(P[:, o + 33:o + 44], KN, QV[r]) @ AV[1 + 2 * ins])[:, RK[1]])
                body = ((P[:, o + 22:o + 44] >= 1) & (P[:, o + 22:o + 44] <= 98)).all(1); a = acc[ins]
                a['lvb'].append(np.log2(np.maximum(vb[body], 1)).mean(0)); a['lva'].append(np.log2(np.maximum(va[body], 1)).mean(0))
                w = DT.decode_dv(X[:, o + 48:o + 52], r, integer=True); a['buy'].append(w[:, 0][w[:, 0] > 0]); a['sell'].append(w[:, 2][w[:, 2] > 0])
                a['chb'].append(np.mean(np.diff(vb[:, 0]) != 0)); a['cha'].append(np.mean(np.diff(va[:, 0]) != 0))
                mb = np.round((np.interp(P[:, o:o + 11], KN, QP[r]) / NW) @ AP[0].T); e = mb[:, 0]; a['up'] += (e > 0).sum(); a['dn'] += (e < 0).sum()
                if ins == 0:
                    ma = np.round((np.interp(P[:, o + 11:o + 22], KN, QP[r]) / NW) @ AP[1].T); spr = np.clip(-(mb[:, 1] + ma[:, 1]), 0, 6)
                    imb = (vb[:, 0] - va[:, 0]) / np.maximum(vb[:, 0] + va[:, 0], 1); qb = np.digitize(imb, BINS) - 1
                    for q in range(5):
                        for sp in np.unique(spr):
                            m0 = body & (qb == q) & (spr == sp); m1 = body & (qb == 4 - q) & (spr == sp)
                            c = C.setdefault((q, sp), [0, 0, 0, 0]); c[0] += y[m0, 0].sum(); c[1] += m0.sum(); c[2] += y[m1, 1].sum(); c[3] += m1.sum()
        print(f'=== {nm} r{r} ({len(idx)} seq)')
        for ins in (0, 1):
            a = acc[ins]; d = np.mean(a['lvb'], 0) - np.mean(a['lva'], 0); buy = np.concatenate(a['buy']); sell = np.concatenate(a['sell']); n = len(idx) * 9950
            print(f'   i{ins}: log2 vol bid-ask by rank {np.round(d, 3).tolist()} | trades buy {len(buy) / n:.4f}/row mean {buy.mean() if len(buy) else 0:.1f} vs sell {len(sell) / n:.4f}/row mean {sell.mean() if len(sell) else 0:.1f} | best-vol change rate bid {np.mean(a["chb"]):.4f} ask {np.mean(a["cha"]):.4f} | mid echo up {a["up"]} down {a["dn"]} ({(a["up"] - a["dn"]) / max(a["up"] + a["dn"], 1):+.4f})')
        tot = [(k, (v[0] / v[1]) - (v[2] / v[3]), min(v[1], v[3])) for k, v in C.items() if v[1] > 2000 and v[3] > 2000]
        wavg = sum(dd * n_ for _, dd, n_ in tot) / max(sum(n_ for _, _, n_ in tot), 1); worst = sorted(tot, key=lambda t: -abs(t[1]))[:4]
        print(f'   labels: E[t0 | q, spread] - E[t1 | -q, spread] weighted mean {wavg:+.3f} ticks; largest cells {[(k, round(dd, 2), n_) for k, dd, n_ in worst]}', flush=True)
