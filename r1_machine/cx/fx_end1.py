"""label statistics and honest-model performance as a function of ROWS TO THE END of the sequence (19999 - t), fine bins.
valid V2 with true mask; honest package predictions NAME (pred dir)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
NAME = sys.argv[1] if len(sys.argv) > 1 else 'HONQ_k'
Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); P = np.load(PRED + NAME + '.npy', mmap_mode='r')
EB = np.array([0, 3, 10, 30, 100, 200, 400, 700, 1000, 1500, 2500, 5000, 10000, 20000]); NB = len(EB) - 1
rte = (L - 1) - np.arange(L); bn = np.digitize(rte, EB[1:])            # bin index 0..NB-1
for r in range(4):
    seqs = np.flatnonzero(sel(r, V2)); acc = np.zeros((NB, 2, 6)); cnt = np.zeros((NB, 4))
    for s in seqs:
        m = np.asarray(M[s]).copy(); m[:WARM] = False
        y = np.clip(np.asarray(Y[s]).astype(np.float64), -2, 2); p = np.clip(np.asarray(P[s]).astype(np.float64), -2, 2)
        run = (y[:, 0] > 1e-6) | (y[:, 1] > 1e-6)
        for b in range(NB):
            q = (bn == b); q[:WARM] = False
            cnt[b] += [q.sum(), (q & m).sum(), (q & m & run).sum(), np.abs(y[q & m]).sum()]
            q = q & m
            if q.any():
                for k in (0, 1):
                    w = np.abs(y[q, k]); acc[b, k] += [w.sum(), (w * y[q, k]).sum(), (w * p[q, k]).sum(), (w * y[q, k] ** 2).sum(), (w * p[q, k] ** 2).sum(), (w * y[q, k] * p[q, k]).sum()]
    W = acc[:, :, 0].sum()
    print(f'\n== r{r}  ({len(seqs)} seqs V2)  {NAME}')
    print(f"{'rows to end':>14s}{'scored%':>8s}{'run%':>7s}{'mean|y|':>8s}{'wshare':>8s}{'ybar0':>8s}{'ybar1':>8s}{'corr0':>8s}{'corr1':>8s}{'slope':>7s}")
    for b in range(NB):
        o = acc[b]; 
        if cnt[b, 1] == 0: continue
        cs = []; sl = []
        for k in (0, 1):
            w = o[k, 0]; yb, pb = o[k, 1] / w, o[k, 2] / w; vy = o[k, 3] / w - yb ** 2; vp = o[k, 4] / w - pb ** 2; cv = o[k, 5] / w - yb * pb; cs.append(cv / np.sqrt(max(vy * vp, 1e-12))); sl.append(cv / max(vp, 1e-12))
        print(f'{EB[b]:6d}-{EB[b + 1]:<7d}{cnt[b, 1] / cnt[b, 0] * 100:8.2f}{cnt[b, 2] / cnt[b, 1] * 100:7.1f}{cnt[b, 3] / cnt[b, 1] / 2:8.3f}{acc[b, :, 0].sum() / W:8.4f}{o[0, 1] / o[0, 0]:8.3f}{o[1, 1] / o[1, 0]:8.3f}{cs[0]:8.3f}{cs[1]:8.3f}{np.mean(sl):7.2f}')
