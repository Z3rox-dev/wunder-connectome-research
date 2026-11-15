"""Label symmetry for the bid/ask mirror (mirror swaps t0 <-> t1 without sign change): per regime, t0 vs t1 in tick units on TRAIN (all rows) and VALID (scored rows, |y| weights):
mean, sd, share of zeros, quantiles, Kolmogorov distance, per-sequence mean(t0 - t1) (directional drift)."""
import numpy as np
from scipy.stats import ks_2samp
UN = np.array([.125, .241, .469, .657])
def reg(f): u = np.load(f); return np.argmin(np.abs(u[:, None] - UN[None]), 1), u
for nm, fy, fu, fm in (('train', '/workspace/cx/data/train_y.npy', '/workspace/cx/data/train_unit.npy', None), ('valid', '/workspace/cx/data/valid_y.npy', '/workspace/cx/data/valid_unit.npy', '/workspace/cx/data/valid_m.npy')):
    Y = np.load(fy, mmap_mode='r'); rg, un = reg(fu); M = np.load(fm, mmap_mode='r') if fm else None
    for r in range(4):
        idx = np.flatnonzero(rg == r); idx = idx[np.linspace(0, len(idx) - 1, min(120, len(idx))).astype(int)]; a = []; b = []; dseq = []
        for s in idx:
            y = np.asarray(Y[s, 99:], np.float64) / un[s]
            if M is not None: m = np.asarray(M[s, 99:]).astype(bool); y = y[m]
            if len(y) == 0: continue
            a.append(y[:, 0]); b.append(y[:, 1]); dseq.append(np.mean(y[:, 0] - y[:, 1]))
        a = np.concatenate(a); b = np.concatenate(b); dseq = np.array(dseq); q = [.01, .1, .25, .5, .75, .9, .99]
        ks = ks_2samp(a[::50], b[::50]).statistic
        print(f'{nm} r{r} ({len(dseq)} seq, {len(a)} rows): t0 mean {a.mean():+.4f} sd {a.std():.3f} zeros {np.mean(a == 0):.3f} q {np.quantile(a, q).round(2)} | t1 mean {b.mean():+.4f} sd {b.std():.3f} zeros {np.mean(b == 0):.3f} q {np.quantile(b, q).round(2)} | KS {ks:.4f} | per-seq mean(t0-t1): mean {dseq.mean():+.4f} sd {dseq.std():.3f}', flush=True)
