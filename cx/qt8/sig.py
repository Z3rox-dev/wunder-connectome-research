"""Instrument signatures per (regime, instrument) from exact decodes on valid fp32: event rate, mid-move rate and size distribution (half ticks), spread distribution, trade rate and sizes (lots),
median log2 volume ranks 1/2/5/10, depth asymmetry bid-ask (log2, ranks 2-10), buy/sell size ratio."""
import numpy as np, sys, torch, pyarrow.parquet as pq, collections
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
sys.path.insert(0, '/workspace/cx/qt3'); import decode_trade as DT
KN = np.arange(100.0); UN = np.array([.125, .241, .469, .657])
v4 = torch.load('/workspace/cx/runs/qtd_v4.pt', weights_only=False); L = v4['L'].numpy(); AV = v4['A'].numpy(); C0 = v4['c0'].numpy(); RK = v4['rank'].numpy(); SG = v4['sign'].numpy()
QV = np.stack([np.concatenate([[0], np.cumsum(np.exp(L[r]))]) + C0[r] for r in range(4)])
px = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); QP = np.asarray(px['q']); AP = [np.asarray(px['A0']), np.asarray(px['A1'])]; NW = float(px['nw'])
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - UN[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
for r in range(4):
    for ins, o in ((0, 0), (1, 52)):
        ev = []; mv = collections.Counter(); spr = collections.Counter(); ntr = 0; sz = []; buy = []; sell = []; lv = []; asy = []; nrows = 0
        for s in np.flatnonzero(rv == r)[:25]:
            t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(o, o + 52)]); X = np.column_stack([t[n_].to_numpy() for n_ in t.column_names]).astype(np.float64); P = ndtr(X) * 99
            ev.append(np.mean((X[1:] != X[:-1]).any(1))); nrows += len(X)
            mb = np.round((np.interp(P[:, 0:11], KN, QP[r]) / NW) @ AP[0].T); ma = np.round((np.interp(P[:, 11:22], KN, QP[r]) / NW) @ AP[1].T)
            mv.update(mb[:, 0][mb[:, 0] != 0].astype(int).tolist()); spr.update((-(mb[:, 1] + ma[:, 1])).astype(int).tolist())
            w = DT.decode_dv(X[:, 48:52], r, integer=True); b_ = w[:, 0][w[:, 0] > 0]; s_ = w[:, 2][w[:, 2] > 0]; buy.append(b_); sell.append(s_)
            body = ((P[:, 22:44] >= 1) & (P[:, 22:44] <= 98)).all(1)
            vb = SG[0][RK[0]][None] * (np.interp(P[body, 22:33], KN, QV[r]) @ AV[2 * ins])[:, RK[0]]; va = SG[1][RK[1]][None] * (np.interp(P[body, 33:44], KN, QV[r]) @ AV[2 * ins + 1])[:, RK[1]]
            lv.append(np.log2(np.maximum(np.r_['1', vb, va], 1))); asy.append(np.mean(np.log2(np.maximum(vb[:, 1:], 1)) - np.log2(np.maximum(va[:, 1:], 1))))
        buy = np.concatenate(buy); sell = np.concatenate(sell); lv = np.concatenate(lv); tm = sum(mv.values()); ts = sum(spr.values())
        print(f'r{r} i{ins}: event rate {np.mean(ev):.3f} | mid moves/row {tm / nrows:.4f} sizes {[(k, round(v / tm, 3)) for k, v in sorted(mv.items(), key=lambda kv: -kv[1])[:4]]} | spread {[(k, round(v / ts, 3)) for k, v in sorted(spr.items(), key=lambda kv: -kv[1])[:3]]} | trades/row buy {len(buy) / nrows:.3f} sell {len(sell) / nrows:.3f} size med {np.median(np.r_[buy, sell]) if len(buy) + len(sell) else 0:.0f} buy/sell size {np.mean(buy) / max(np.mean(sell), 1e-9) if len(buy) and len(sell) else 0:.2f} | log2 vol med rank1/2/5/10 bid {np.median(lv[:, [0, 1, 4, 9]], 0).round(2)} | depth asym {np.mean(asy):+.2f}', flush=True)
