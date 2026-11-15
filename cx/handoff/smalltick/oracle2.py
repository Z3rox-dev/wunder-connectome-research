"""Q1 granularity: how much future does the small-tick label need? Oracle = LightGBM residual (init c*p) with
(i) next change + 2nd change only, (ii) decoded mid path over next 8 events, (iii) 64 events, (iv) decoded mid move at fixed row horizons +5/+20/+100 rows.
argv: regime threads"""
import sys, numpy as np, lightgbm as lgb, time
import tab
g = int(sys.argv[1]); NT = int(sys.argv[2]); t0 = time.time()
T = tab.table(g, 8); E = tab.Ev(T, g); mt = T['meta']; print('built', f'{time.time() - t0:.0f}s', flush=True)
Y, P, H = E.Y, E.P, E.H; la = np.log1p(mt[:, 13])
ORP = dict(objective='regression', learning_rate=0.1, num_leaves=31, min_data_in_leaf=1000, feature_fraction=0.9, lambda_l2=1, max_bin=63, verbose=-1, num_threads=NT)
op, op2 = T['o_path'], T['o_path2']
# o_path2 cols: 0-11 cm at next events [1,2,3,4,6,8,12,16,24,32,48,64], 12 max64, 13 min64, 14-17 runmax 8/16/32/64, 18-21 runmin, 22-28 cm at rows +5,+20,+50,+100,+200,+500,+1000
G = {'next 1 (full)': T['o_dx1'], 'next 2': np.c_[T['o_dx1'], op[:, [1] + list(range(10, 33))]],
     'path 4 ev': np.c_[T['o_dx1'], op[:, :4]], 'path 8 ev': np.c_[T['o_dx1'], op[:, :10]], 'path 16 ev': np.c_[T['o_dx1'], op2[:, :8], op2[:, [14, 15, 18, 19]]],
     'path 64 ev': np.c_[T['o_dx1'], op2[:, :22]],
     'mid +5 rows': op2[:, [22]], 'mid +20 rows': op2[:, [22, 23]], 'mid +100 rows': op2[:, 22:26], 'mid +1000 rows': op2[:, 22:29]}
del T
res = {}
for nm, Z in G.items():
    out = []
    for h in (1, 0):
        f, e = H != h, H == h; base = P[e]; X = np.c_[P, la, Z]; pr = np.zeros((e.sum(), 2))
        for k in range(2):
            yk = np.clip(Y[f, k], -2, 2); ww = np.abs(yk); c = (ww * yk * P[f, k]).sum() / (ww * P[f, k] ** 2).sum()
            b = lgb.train(ORP, lgb.Dataset(X[f], yk, weight=ww, init_score=c * P[f, k]), 150); pr[:, k] = c * P[e, k] + b.predict(X[e])
        out.append(E.report('O ' + nm, h, pr, base) - E.glob(h, base))
    res[nm] = out
print(f'SUMMARY oracle2 r{g}:'); [print(f'   {k:16s} {v[0]:+.5f} {v[1]:+.5f} mean {np.mean(v):+.5f}') for k, v in res.items()]
print(f'done {time.time() - t0:.0f}s')
