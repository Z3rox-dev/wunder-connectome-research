"""period shift of label statistics on scored-like rows: per regime x age cell, TRAIN (pm weights) vs VALID (pm weights, true mask).
weights w = |y| * m.  prints weight share inside the regime, weighted mean ybar (t0,t1), share of weight on 'run' rows (winner > 0), mean |y| etc."""
import numpy as np, sys
from multiprocessing import Pool
D = '/workspace/cx/data/'; L, WARM = 20000, 99
UN = np.array([.125, .241, .469, .657]); EDG = [20, 100, 300, 1000]; NC = 5; CELLN = ['0-20', '20-100', '100-300', '300-1k', '>=1k']
def one(a):
    kind, s = a
    X = np.load(D + kind + '_x.npy', mmap_mode='r'); Y = np.load(D + kind + '_y.npy', mmap_mode='r')
    x110 = np.asarray(X[s, :, 110]).astype(np.float32); y = np.clip(np.asarray(Y[s]).astype(np.float64), -2, 2)
    ev = x110 < -5; pos = np.arange(L); last = np.maximum.accumulate(np.where(ev, pos, -1)); age = np.where(last >= 0, pos - last, 99999); c = np.digitize(age, EDG)
    out = {}
    if kind == 'train': ms = {'pm': np.asarray(np.load(D + 'train_pm.npy', mmap_mode='r')[s]).astype(np.float64)}
    else: ms = {'pm': np.asarray(np.load(D + 'valid_pm_fromv2.npy', mmap_mode='r')[s]).astype(np.float64), 'true': np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[s]).astype(np.float64)}
    res = {}
    for mk, m in ms.items():
        m = m.copy(); m[:WARM] = 0
        st = np.zeros((NC, 2, 6))
        for k in (0, 1):
            w = np.abs(y[:, k]) * m; run = (y[:, k] > 1e-6) | (y[:, 1 - k] > 1e-6)     # a winner exists on either side
            for cc in range(NC):
                q = c == cc
                st[cc, k] = [w[q].sum(), (w[q] * y[q, k]).sum(), (w[q] * y[q, k] ** 2).sum(), (w[q] * run[q]).sum(), m[q].sum(), (m[q] * run[q]).sum()]
        res[mk] = st
    return kind, s, res
if __name__ == '__main__':
    r = np.random.RandomState(1); tr = np.sort(r.choice(10607, int(sys.argv[1]) if len(sys.argv) > 1 else 2400, replace=False)); va = np.arange(1873)
    ut = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1); uv = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
    with Pool(32) as p: R = p.map(one, [('train', int(s)) for s in tr] + [('valid', int(s)) for s in va], chunksize=8)
    acc = {}
    for kind, s, res in R:
        reg = (ut if kind == 'train' else uv)[s]
        for mk, st in res.items(): acc.setdefault((kind, mk), np.zeros((4, NC, 2, 6)))[reg] += st
    for key in (('train', 'pm'), ('valid', 'pm'), ('valid', 'true')):
        A = acc[key]; print(f'\n=== {key}   regime weight shares (t0): ' + ' '.join(f'{A[r, :, 0, 0].sum() / A[:, :, 0, 0].sum():.3f}' for r in range(4)) + '   global ybar t0/t1: %.3f %.3f' % tuple(A[:, :, k, 1].sum() / A[:, :, k, 0].sum() for k in (0, 1)))
        for r in range(4):
            print(f' r{r}: ybar_all t0/t1 {A[r, :, 0, 1].sum() / A[r, :, 0, 0].sum():+.3f} {A[r, :, 1, 1].sum() / A[r, :, 1, 0].sum():+.3f}   run w-share {A[r, :, :, 3].sum() / A[r, :, :, 0].sum():.3f}  run row-share {A[r, :, :, 5].sum() / A[r, :, :, 4].sum():.3f}')
            for cc in range(NC):
                a = A[r, cc]; w = a[:, 0]
                print(f'    {CELLN[cc]:8s} wshare {w.sum() / A[r, :, :, 0].sum():.3f}  ybar {a[0, 1] / w[0]:+.3f} {a[1, 1] / w[1]:+.3f}  sd_y {np.sqrt(a[0, 2] / w[0] - (a[0, 1] / w[0]) ** 2):.3f}  run w {a[:, 3].sum() / w.sum():.3f} rows {a[:, 5].sum() / a[:, 4].sum():.3f}  mrows {a[0, 4]:.0f}')
