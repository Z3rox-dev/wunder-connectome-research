"""Why does r3 cluster c1 gain so much from the mirror?  Per cluster (r3, train and valid, fp16 data, exact decodes): event/mid-move rates of i0 and i1, depth asymmetry bid-ask (log2, ranks 1-10),
buy/sell trade rates and sizes, spread, best volumes, activity a3, label stats (|t| mean, zeros, mean t0 - t1, per-seq |mean(t0 - t1)| = directional drift), mid drift per sequence (net echo / moves)."""
import numpy as np, sys, torch
from scipy.special import ndtr
sys.path.insert(0, '/workspace/cx/qt3'); import decode_trade as DT
KN = np.arange(100.0); UN = np.array([.125, .241, .469, .657])
v4 = torch.load('/workspace/cx/runs/qtd_v4.pt', weights_only=False); L = v4['L'].numpy(); AV = v4['A'].numpy(); C0 = v4['c0'].numpy(); RK = v4['rank'].numpy(); SG = v4['sign'].numpy()
QV = np.stack([np.concatenate([[0], np.cumsum(np.exp(L[r]))]) + C0[r] for r in range(4)])
px = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); QP = np.asarray(px['q']); AP = [np.asarray(px['A0']), np.asarray(px['A1'])]; NW = float(px['nw'])
r = 3
for nm in ('train', 'valid'):
    X_ = np.load(f'/workspace/cx/data/{nm}_x.npy', mmap_mode='r'); Y_ = np.load(f'/workspace/cx/data/{nm}_y.npy', mmap_mode='r'); un = np.load(f'/workspace/cx/data/{nm}_unit.npy'); rg = np.argmin(np.abs(un[:, None] - UN[None]), 1); CL = np.load(f'/workspace/cx/data/lt_cluster_{nm}.npy')
    print(f'=== {nm} r3: cluster sizes', {c: int(np.sum((rg == 3) & (CL == c))) for c in (0, 1, 2)})
    for c in (0, 1, 2):
        idx = np.flatnonzero((rg == r) & (CL == c)); idx = idx[np.linspace(0, len(idx) - 1, min(40, len(idx))).astype(int)]; S = {k: [] for k in ('ev0', 'ev1', 'mv0', 'mv1', 'asy0', 'asy1', 'buy0', 'sell0', 'bsz0', 'ssz0', 'buy1', 'sell1', 'spr0', 'v1b0', 'a3', 'absy', 'zero', 'd01', 'seqdrift', 'middrift0', 'middrift1', 'corr01')}
        for s in idx:
            X = np.asarray(X_[s, 99::2], np.float64); P = ndtr(X) * 99; y = np.asarray(Y_[s, 99::2], np.float64) / un[s]; mids = []
            for ins, o in ((0, 0), (1, 52)):
                S[f'ev{ins}'].append(np.mean((X[1:, o:o + 52] != X[:-1, o:o + 52]).any(1)))
                mb = np.round((np.interp(P[:, o:o + 11], KN, QP[r]) / NW) @ AP[0].T); ma = np.round((np.interp(P[:, o + 11:o + 22], KN, QP[r]) / NW) @ AP[1].T); e = mb[:, 0]
                S[f'mv{ins}'].append(np.mean(e != 0)); S[f'middrift{ins}'].append(abs(e.sum()) / max(np.abs(e).sum(), 1)); mids.append(np.cumsum(e))
                body = ((P[:, o + 22:o + 44] >= 1) & (P[:, o + 22:o + 44] <= 98)).all(1)
                vb = SG[0][RK[0]][None] * (np.interp(P[:, o + 22:o + 33], KN, QV[r]) @ AV[2 * ins])[:, RK[0]]; va = SG[1][RK[1]][None] * (np.interp(P[:, o + 33:o + 44], KN, QV[r]) @ AV[2 * ins + 1])[:, RK[1]]
                if body.any(): S[f'asy{ins}'].append(np.mean(np.log2(np.maximum(vb[body], 1)) - np.log2(np.maximum(va[body], 1))))
                w = DT.decode_dv(X[:, o + 48:o + 52], r, integer=True)
                S[f'buy{ins}'].append(np.mean(w[:, 0] > 0)); S[f'sell{ins}'].append(np.mean(w[:, 2] > 0))
                if ins == 0:
                    S['bsz0'].append(w[:, 0][w[:, 0] > 0].mean() if (w[:, 0] > 0).any() else np.nan); S['ssz0'].append(w[:, 2][w[:, 2] > 0].mean() if (w[:, 2] > 0).any() else np.nan)
                    S['spr0'].append(np.mean(-(mb[:, 1] + ma[:, 1]))); S['v1b0'].append(np.median(np.log2(np.maximum(np.r_[vb[body, 0], va[body, 0]], 1))) if body.any() else np.nan)
            d0 = np.diff(mids[0][::50]); d1 = np.diff(mids[1][::50]); S['corr01'].append(np.corrcoef(d0, d1)[0, 1] if d0.std() > 0 and d1.std() > 0 else np.nan)
            S['a3'].append(np.mean(X[:, 107])); S['absy'].append(np.mean(np.abs(y))); S['zero'].append(np.mean(y == 0)); S['d01'].append(np.mean(y[:, 0] - y[:, 1])); S['seqdrift'].append(abs(np.mean(y[:, 0] - y[:, 1])))
        f = {k: np.nanmean(v) for k, v in S.items()}
        print(f'  c{c} ({len(idx)} seq): events i0 {f["ev0"]:.3f} i1 {f["ev1"]:.3f} | mid moves/row i0 {f["mv0"]:.4f} i1 {f["mv1"]:.4f} | |net drift|/moves i0 {f["middrift0"]:.3f} i1 {f["middrift1"]:.3f} | corr i0-i1 50-row moves {f["corr01"]:.3f} | depth asym i0 {f["asy0"]:+.3f} i1 {f["asy1"]:+.3f} | trades i0 buy {f["buy0"]:.4f} sell {f["sell0"]:.4f} size {f["bsz0"]:.1f}/{f["ssz0"]:.1f} | i1 buy {f["buy1"]:.4f} sell {f["sell1"]:.4f} | spread {f["spr0"]:.2f} | log2 best vol {f["v1b0"]:.2f} | a3 {f["a3"]:+.2f} | |y| {f["absy"]:.3f} zeros {f["zero"]:.3f} mean(t0-t1) {f["d01"]:+.3f} per-seq |mean(t0-t1)| {f["seqdrift"]:.3f}', flush=True)
