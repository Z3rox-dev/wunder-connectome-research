"""Variants of fe_test.py that are less prone to sequence-identity overfitting: (a) ridge correction on standardised features (residual of a*p), (b) strongly regularised GBM on FAST features only
(horizons <= 64 rows, no birth size / 512 / 1024 windows / age), both vs base and vs the p-only control."""
import numpy as np, sys
exec(open('/workspace/cx/qt7/fe_test.py').read().split("if __name__ == '__main__':")[0])
if __name__ == '__main__':
    p = np.zeros((len(V2), 20000, 2), np.float32)
    for f in ('QDF', 'QDFM'):
        for sd in (96, 197, 300): p += np.load(QD + f'v2_{f}_s{sd}.npz')['v'].astype(np.float32) / 6
    with Pool(3) as pool: out = pool.map(feats, range(len(V2)), chunksize=8)
    names = out[0][3]; Xf = np.concatenate([o[0] for o in out]); Y = np.concatenate([o[1] for o in out]); K = np.concatenate([o[2] for o in out]); R = np.array([o[4] for o in out])[K]
    Pm = []
    for k in range(len(V2)):
        s = int(V2[k]); m = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet').read_row_group(s, columns=['is_scored'])['is_scored'].to_numpy().astype(bool); m[:99] = False; Pm.append(p[k][m])
    Pm = np.concatenate(Pm); rs = np.random.RandomState(7); half = np.zeros(len(V2), int)
    for r in range(4): ks = np.flatnonzero(RV[V2] == r); half[ks[rs.permutation(len(ks))[: len(ks) // 2]]] = 1
    H = half[K]
    slow = [i for i, n in enumerate(names) if any(x in n for x in ('512', '1024', 'birth', 'age', 'a3', 'a2'))]; fast = [i for i in range(len(names)) if i not in slow]
    prm = dict(objective='regression', learning_rate=.03, num_leaves=7, min_data_in_leaf=3000, feature_fraction=.6, bagging_fraction=.7, bagging_freq=1, lambda_l2=50.0, verbose=-1, num_threads=4)
    preds = {k: np.zeros_like(Pm) for k in ('ridge', 'gbm_fast', 'ctl')}
    for r in range(4):
        for tg in (0, 1):
            for h in (0, 1):
                tr = (R == r) & (H == h); te = (R == r) & (H != h); yt = np.clip(Y[tr, tg], -2, 2); w = np.abs(yt); pt = Pm[tr, tg]; a = np.sum(w * yt * pt) / np.sum(w * pt * pt)
                Z = Xf[:, :]; mu = Z[tr].mean(0); sd = Z[tr].std(0) + 1e-6; Zs = np.clip((Z - mu) / sd, -6, 6)
                Ar = Zs[tr] * np.sqrt(w)[:, None]; b = (yt - a * pt) * np.sqrt(w); lam = 1e3 * len(yt) / 1e5
                coef = np.linalg.solve(Ar.T @ Ar + lam * np.eye(Ar.shape[1]), Ar.T @ b); preds['ridge'][te, tg] = a * Pm[te, tg] + Zs[te] @ coef
                for kind, ZZ in (('gbm_fast', np.c_[Pm, Xf[:, fast]]), ('ctl', Pm)):
                    bst = lgb.train(prm, lgb.Dataset(ZZ[tr], yt, weight=w, init_score=a * pt), num_boost_round=150); preds[kind][te, tg] = a * Pm[te, tg] + bst.predict(ZZ[te])
    def sc(mask, pred): return np.mean([wcorr_np(Y[mask, tg], pred[mask, tg]) for tg in (0, 1)])
    for r in range(4):
        for h in (0, 1):
            mm = (R == r) & (H != h); b0 = sc(mm, Pm)
            print(f'r{r} eval half {1 - h}: base {b0:.5f} | ctl(p only) {sc(mm, preds["ctl"]) - b0:+.5f} | ridge(all feats) {sc(mm, preds["ridge"]) - b0:+.5f} | gbm fast feats {sc(mm, preds["gbm_fast"]) - b0:+.5f} (- ctl {sc(mm, preds["gbm_fast"]) - sc(mm, preds["ctl"]):+.5f})', flush=True)
