"""Site-oriented: per-regime affine recalibration fitted on V1 with TRAIN-MIX sequence weights (site ~ train-mix), tested on V2 train-mix and plain."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import *
from scipy.optimize import minimize
name = sys.argv[1]
VY = np.clip(np.asarray(np.load(D + 'valid_y.npy', mmap_mode='r')[:]), -2, 2); M = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).copy(); M[:, :99] = False
UV = np.load(D + 'valid_unit.npy'); UT = np.load(D + 'train_unit.npy'); US = np.array((0.125, 0.241, 0.469, 0.657)); reg = lambda U: np.argmin(np.abs(U[:, None] - US[None]), 1)
rv = reg(UV); rt = reg(UT); sw = (np.bincount(rt, minlength=4) / len(rt) / (np.bincount(rv, minlength=4) / len(rv)))[rv]; sp = splits()
P = np.load(f'/dev/shm/v_{name}.npy').astype(np.float32)
def wc(y, p, w): my = (w * y).sum() / w.sum(); mp = (w * p).sum() / w.sum(); return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum())
for t in (0, 1):
    D_ = {}
    for k in ('v1', 'v2'):
        i = sp[k]; m = M[i]; y = VY[i][..., t][m].astype(np.float64); p = P[i][..., t][m].astype(np.float64); r = np.repeat(rv[i], m.sum(1)); s = np.repeat(sw[i], m.sum(1))
        D_[k] = (y, p, r, s)
    def f(th, k, mix):
        y, p, r, s = D_[k]; a = np.r_[1.0, th[:3]][r]; b = np.r_[0.0, th[3:]][r]; return wc(y, np.clip(a * p + b, -2, 2), np.abs(y) * (s if mix else 1))
    o = minimize(lambda th: -f(th, 'v1', True), np.r_[1, 1, 1, 0, 0, 0.], method='Nelder-Mead', options=dict(maxiter=800, xatol=1e-3, fatol=1e-6)); z = np.r_[1, 1, 1, 0, 0, 0.]
    print(f'{name} t{t}: V2 mix-treno {f(z, "v2", True):.4f} -> {f(o.x, "v2", True):.4f} | V2 normale {f(z, "v2", False):.4f} -> {f(o.x, "v2", False):.4f} | parametri (scala regimi 1-3, offset 1-3) {o.x.round(3)}', flush=True)
