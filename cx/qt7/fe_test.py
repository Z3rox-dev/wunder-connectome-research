"""Do memory features on the EXACT decoded quantities carry information the model lacks?  (11-10, workspace-65; CPU only)
Base p = mean of 6 members never trained on V2 (QDF / QDFM s96/197/300).  V2 split in two halves by sequence (balanced per regime); LightGBM per regime x target on half A
(init_score = a * p, weights |y| on scored rows), evaluated on half B with the official metric; then swapped.  Control = same GBM with features [p0, p1] only."""
import numpy as np, sys, torch, time, pyarrow.parquet as pq, lightgbm as lgb
from scipy.special import ndtr
from scipy.signal import lfilter
from multiprocessing import Pool
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
sys.path.insert(0, '/workspace/cx'); from common import splits, wcorr_np
sys.path.insert(0, '/workspace/cx/qt3'); import decode_trade as DT
KN = np.arange(100.0); UN = np.array([.125, .241, .469, .657])
v4 = torch.load('/workspace/cx/runs/qtd_v4.pt', weights_only=False); L = v4['L'].numpy(); AV = v4['A'].numpy(); C0 = v4['c0'].numpy(); RK = v4['rank'].numpy(); SG = v4['sign'].numpy()
QV = np.stack([np.concatenate([[0], np.cumsum(np.exp(L[r]))]) + C0[r] for r in range(4)])
px = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); QP = np.asarray(px['q']); AP = [np.asarray(px['A0']), np.asarray(px['A1'])]; NW = float(px['nw'])
U = np.load('/workspace/cx/data/valid_unit.npy'); RV = np.argmin(np.abs(U[:, None] - UN[None]), 1); V2 = np.asarray(splits()['v2']); CL = np.load('/workspace/cx/data/lt_cluster_valid.npy')
QD = '/tmp/claude-0/-workspace/e286fa8a-4cbd-460c-96ef-38002a7b8a8c/scratchpad/w/q/'
def ema(x, tau): a = 1.0 / tau; return lfilter([a], [1, -(1 - a)], x)
def wsum(x, w): c = np.cumsum(np.r_[0.0, x]); i = np.arange(len(x)); return c[i + 1] - c[np.maximum(i + 1 - w, 0)]
def slog(x): return np.sign(x) * np.log1p(np.abs(x))
def since_change(ch):
    idx = np.where(ch, np.arange(len(ch)), 0); np.maximum.accumulate(idx, out=idx); return np.arange(len(ch)) - idx, idx
NAMES = []
def feats(k):
    s = int(V2[k]); r = int(RV[s]); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); t = pf.read_row_group(s)
    X = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(112)]).astype(np.float64); m = t['is_scored'].to_numpy().astype(bool)
    y = np.column_stack([t['t0'].to_numpy(), t['t1'].to_numpy()]).astype(np.float64); P = ndtr(X) * 99; F = {}; mids = []; diag = []
    for ins, o in ((0, 0), (1, 52)):
        vb = np.maximum(SG[0][RK[0]][None] * (np.interp(P[:, o + 22:o + 33], KN, QV[r]) @ AV[2 * ins])[:, RK[0]], 0); va = np.maximum(SG[1][RK[1]][None] * (np.interp(P[:, o + 33:o + 44], KN, QV[r]) @ AV[2 * ins + 1])[:, RK[1]], 0)
        mb = np.round((np.interp(P[:, o:o + 11], KN, QP[r]) / NW) @ AP[0].T); ma = np.round((np.interp(P[:, o + 11:o + 22], KN, QP[r]) / NW) @ AP[1].T)
        w = DT.decode_dv(X[:, o + 48:o + 52], r, integer=True); X1 = np.maximum(w[:, 0], 0); X2 = np.maximum(w[:, 2], 0)      # buy (hits ask), sell (hits bid)
        e = mb[:, 0]; mid = np.cumsum(e); mids.append(mid); pb = mid + mb[:, 1]; pa = mid - ma[:, 1]      # absolute best prices in half ticks (bid below, ask above the mid)
        chb = np.r_[True, pb[1:] != pb[:-1]]; cha = np.r_[True, pa[1:] != pa[:-1]]
        if ins == 0: diag.append(np.mean(chb[1:] & ~(X[1:, 110] <= -5.199)))
        g = f'i{ins}_'; v1b = vb[:, 0]; v1a = va[:, 0]
        dvb = np.r_[0, np.diff(v1b)]; dva = np.r_[0, np.diff(v1a)]; netb = np.where(chb, 0, dvb + X2); neta = np.where(cha, 0, dva + X1)      # add - cancel on unchanged best level
        canb = np.maximum(-netb, 0); cana = np.maximum(-neta, 0)
        for tau in (8, 64, 512): F[g + f'buy{tau}'] = np.log1p(ema(X1, tau)); F[g + f'sell{tau}'] = np.log1p(ema(X2, tau)); F[g + f'net{tau}'] = slog(ema(X1 - X2, tau))
        for tau in (8, 64):
            F[g + f'deplb{tau}'] = np.log1p(v1b) - np.log(ema(X2 + canb, tau) + 1e-3); F[g + f'depla{tau}'] = np.log1p(v1a) - np.log(ema(X1 + cana, tau) + 1e-3)
        F[g + 'cansh_b'] = ema(canb, 64) / (ema(canb + X2, 64) + 1e-6); F[g + 'cansh_a'] = ema(cana, 64) / (ema(cana + X1, 64) + 1e-6)
        for side, ch, v1 in (('b', chb, v1b), ('a', cha, v1a)):
            age, i0 = since_change(ch); birth = v1[i0]; F[g + f'age_{side}'] = np.log1p(age); F[g + f'birth_{side}'] = np.log1p(birth); F[g + f'frac_{side}'] = v1 / np.maximum(birth, 1)
        for nm, kk in (('imb1', 1), ('imb3', 3), ('imb10', 10)):
            sb = vb[:, :kk].sum(1); sa = va[:, :kk].sum(1); F[g + nm] = (sb - sa) / np.maximum(sb + sa, 1)
        F[g + 'dimb1_8'] = F[g + 'imb1'] - np.r_[np.zeros(8), F[g + 'imb1'][:-8]]; F[g + 'dimb3_8'] = F[g + 'imb3'] - np.r_[np.zeros(8), F[g + 'imb3'][:-8]]
        ofi = np.where(pb >= np.r_[pb[0], pb[:-1]], v1b, 0) - np.where(pb <= np.r_[pb[0], pb[:-1]], np.r_[v1b[0], v1b[:-1]], 0) - (np.where(pa <= np.r_[pa[0], pa[:-1]], v1a, 0) - np.where(pa >= np.r_[pa[0], pa[:-1]], np.r_[v1a[0], v1a[:-1]], 0))
        for tau in (8, 64): F[g + f'ofi{tau}'] = slog(ema(ofi, tau))
        for wd in (16, 128, 1024): F[g + f'nmid{wd}'] = wsum((e != 0).astype(float), wd); F[g + f'rv{wd}'] = np.log1p(wsum(np.abs(e), wd))
        F[g + 'spread'] = -(mb[:, 1] + ma[:, 1]); F[g + 'lv1b'] = np.log1p(v1b); F[g + 'lv1a'] = np.log1p(v1a)
    basis = mids[1] - mids[0]; F['basis_d8'] = basis - np.r_[np.full(8, basis[0]), basis[:-8]]; F['basis_d64'] = basis - np.r_[np.full(64, basis[0]), basis[:-64]]
    for j, nm in ((0, 'a0'), (2, 'a2'), (3, 'a3'), (5, 'a5'), (6, 'a6'), (7, 'a7')): F[nm] = X[:, 104 + j]
    sel = m.copy(); sel[:99] = False; names = list(F.keys())
    return np.stack([F[n][sel] for n in names], 1).astype(np.float32), y[sel].astype(np.float32), np.full(sel.sum(), k), names, r, float(np.mean(diag))
if __name__ == '__main__':
    t0 = time.time(); p = np.zeros((len(V2), 20000, 2), np.float32)
    for f in ('QDF', 'QDFM'):
        for sd in (96, 197, 300): p += np.load(QD + f'v2_{f}_s{sd}.npz')['v'].astype(np.float32) / 6
    with Pool(3) as pool: out = pool.map(feats, range(len(V2)), chunksize=8)
    names = out[0][3]; Xf = np.concatenate([o[0] for o in out]); Y = np.concatenate([o[1] for o in out]); K = np.concatenate([o[2] for o in out]); R = np.array([o[4] for o in out])[K]
    print(f'features {Xf.shape} in {time.time() - t0:.0f}s; abs-best-bid changes without an i0 quote change (diag, should be ~0): {np.mean([o[5] for o in out]):.4f}', flush=True)
    Pm = []
    for k in range(len(V2)):
        s = int(V2[k]); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); m = pf.read_row_group(s, columns=['is_scored'])['is_scored'].to_numpy().astype(bool); m[:99] = False; Pm.append(p[k][m])
    Pm = np.concatenate(Pm); assert len(Pm) == len(Y)
    rs = np.random.RandomState(7); half = np.zeros(len(V2), int)
    for r in range(4): ks = np.flatnonzero(RV[V2] == r); half[ks[rs.permutation(len(ks))[: len(ks) // 2]]] = 1
    H = half[K]; CLr = CL[V2][K]
    prm = dict(objective='regression', learning_rate=.03, num_leaves=15, min_data_in_leaf=400, feature_fraction=.7, bagging_fraction=.8, bagging_freq=1, lambda_l2=10.0, verbose=-1, num_threads=4)
    res = {}; imp = np.zeros(len(names) + 2); full_pred = np.zeros_like(Pm); ctl_pred = np.zeros_like(Pm)
    for r in range(4):
        for tg in (0, 1):
            for h in (0, 1):
                tr = (R == r) & (H == h); te = (R == r) & (H != h); yt = np.clip(Y[tr, tg], -2, 2); w = np.abs(yt); pt = Pm[tr, tg]
                a = np.sum(w * yt * pt) / np.sum(w * pt * pt)
                for kind, Z in (('full', np.c_[Pm, Xf]), ('ctl', Pm)):
                    ds = lgb.Dataset(Z[tr], yt, weight=w, init_score=a * pt); bst = lgb.train(prm, ds, num_boost_round=300)
                    pr = a * Pm[te, tg] + bst.predict(Z[te])
                    (full_pred if kind == 'full' else ctl_pred)[te, tg] = pr
                    if kind == 'full': imp += bst.feature_importance('gain')
    def sc(mask, pred): return np.mean([wcorr_np(Y[mask, tg], pred[mask, tg]) for tg in (0, 1)])
    allm = np.ones(len(Y), bool)
    print(f'GLOBAL: base {sc(allm, Pm):.5f}  control {sc(allm, ctl_pred):.5f}  full {sc(allm, full_pred):.5f}')
    for r in range(4):
        for h in (0, 1):
            mm = (R == r) & (H != h)
            print(f'  r{r} eval half {1 - h}: base {sc(mm, Pm):.5f} | control {sc(mm, ctl_pred) - sc(mm, Pm):+.5f} | full {sc(mm, full_pred) - sc(mm, Pm):+.5f} | full - control {sc(mm, full_pred) - sc(mm, ctl_pred):+.5f}', flush=True)
    for c in (0, 1, 2):
        mm = (R == 3) & (CLr == c)
        if mm.sum(): print(f'  r3 cluster c{c}: base {sc(mm, Pm):.5f} | full - control {sc(mm, full_pred) - sc(mm, ctl_pred):+.5f} | full - base {sc(mm, full_pred) - sc(mm, Pm):+.5f}')
    o = np.argsort(-imp); nm2 = ['p0', 'p1'] + names; tot = imp.sum()
    print('feature gain share (top 30):', [(nm2[i], round(imp[i] / tot, 4)) for i in o[:30]])
