"""11-10 exact QT decode: ONE quantile map per regime for all 44 volume columns (verified: slopes agree across columns, sides and instruments within a regime).
Collect exact edge samples (stepA3.work) over all valid sequences, key = (regime, b1, b2), robust solve of the 99 log-slopes per regime.  -> qt/Lreg.npy (4, 99)"""
import numpy as np, sys, time
from multiprocessing import Pool
sys.argv = ['x', '500', '1', '600']
exec(open('/workspace/cx/qt/stepA3.py').read().split("if __name__ == '__main__':")[0])
from scipy.optimize import least_squares
FULL = idx.copy()
def w2(k):
    global idx
    res = []
    for s in FULL[k::4]:
        idx = np.array([s]); E, _, _ = work(0)
        if len(E): res.append(np.column_stack([np.full(len(E), rv[s]), E[:, 1], E[:, 2], E[:, 3]]))
    return np.concatenate(res) if res else np.zeros((0, 4))
if __name__ == '__main__':
    t0 = time.time()
    with Pool(4) as p: R = np.concatenate(p.map(w2, range(4)))
    sw = R[:, 1] > R[:, 2]; R[sw] = np.column_stack([R[sw, 0], R[sw, 2], R[sw, 1], -R[sw, 3]]); print('edge samples', len(R), 'time', round(time.time() - t0), flush=True)
    key = (R[:, 0] * 10000 + R[:, 1] * 100 + R[:, 2]).astype(np.int64); o = np.argsort(key, kind='stable'); R = R[o]; key = key[o]
    uk, st, cnt = np.unique(key, return_index=True, return_counts=True); med = np.array([np.median(R[s:s + c, 3]) for s, c in zip(st, cnt)]); frac = np.array([np.mean(np.abs(R[s:s + c, 3] - m) < 1e-3) for s, c, m in zip(st, cnt, med)])
    reg = uk // 10000; b1 = (uk // 100) % 100; b2 = uk % 100; L = np.zeros((4, 99)); np.set_printoptions(linewidth=250, precision=3, suppress=True)
    for r in range(4):
        m = (reg == r) & (cnt >= 3); i0 = b1[m]; i1 = b2[m]; y = med[m]; w = np.minimum(np.sqrt(cnt[m]), 10.0) * frac[m]
        adj = {int(a): v for a, c_, v in zip(i0, i1, y) if c_ - a == 1}; x0 = np.r_[0, np.cumsum([adj.get(b, 0.0) for b in range(98)])]; x0 -= x0[49]
        def res(x): return np.r_[(x[i1] - x[i0] - y) * w, 1e-4 * (x[2:] - 2 * x[1:-1] + x[:-2]), x[49]]
        s = least_squares(res, x0, loss='soft_l1', f_scale=1e-3, max_nfev=300); L[r] = s.x; e = np.abs(s.x[i1] - s.x[i0] - y)
        seen = np.zeros(99, bool); seen[i0] = True; seen[i1] = True; missing = [b for b in range(98) if b not in adj]
        print(f'regime {r}: edges {m.sum()} (adjacent {len(adj)}/98, missing adjacent: {missing}); fitted within 1e-3: {np.mean(e < 1e-3):.3f}, within 1e-4: {np.mean(e < 1e-4):.3f}; samples {int(cnt[m].sum())}')
        print('   log-slope at bins 0,1,2,5,10,20,30,40,49,60,70,80,90,95,96,97,98:', L[r, [0, 1, 2, 5, 10, 20, 30, 40, 49, 60, 70, 80, 90, 95, 96, 97, 98]])
    np.save('/workspace/cx/qt/Lreg.npy', L); np.savez('/workspace/cx/qt/edges_reg.npz', reg=reg, b1=b1, b2=b2, med=med, cnt=cnt, frac=frac)
