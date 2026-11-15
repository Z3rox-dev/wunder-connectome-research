import numpy as np, sys, os
REG = int(sys.argv[1]); BASE = sys.argv[2]
d = np.load(f'/dev/shm/lvl/r{REG}.npz'); seq = d['seq']; row = d['row']; y = np.clip(d['y'].astype(np.float64), -2, 2)
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V2 = np.sort(vp[936:]); use = np.isin(seq, V2)
P = np.load(BASE, mmap_mode='r'); p = np.zeros((len(seq), 2), np.float64)
for s in np.unique(seq): i = seq == s; p[i] = np.asarray(P[s])[row[i]].astype(np.float64)
p = np.clip(p, -2, 2); seq = seq[use]; y = y[use]; p = p[use]; W = np.abs(y); us = np.unique(seq)
def wp(pp, yy=None, i=None):
    yy = y if yy is None else yy
    if i is not None: pp = pp[i]; yy = yy[i]
    r = []
    for k in (0, 1):
        w = np.abs(yy[:, k]); sw = w.sum(); my = (w * yy[:, k]).sum() / sw; mp = (w * pp[:, k]).sum() / sw
        r.append((w * (yy[:, k] - my) * (pp[:, k] - mp)).sum() / np.sqrt((w * (yy[:, k] - my) ** 2).sum() * (w * (pp[:, k] - mp) ** 2).sum()))
    return float(np.mean(r))
b0 = wp(p); print('base', round(b0, 5))
for k in (0, 1):
    w = W[:, k]; sw = w.sum(); my = (w * y[:, k]).sum() / sw; mp = (w * p[:, k]).sum() / sw; slope = (w * (y[:, k] - my) * (p[:, k] - mp)).sum() / (w * (p[:, k] - mp) ** 2).sum()
    print(f't{k}: weighted mean y {my:+.4f}  weighted mean p {mp:+.4f}  slope y on p {slope:.4f}; unweighted mean y {y[:, k].mean():+.4f} p {p[:, k].mean():+.4f}; value shares of y: ' + ' '.join(f'{v:+.2f}:{(np.round(y[:, k] / .657) == v).mean():.3f}' for v in (-3, -2, -1, 0, 1, 2, 3)))
dd = p[:, 0] - p[:, 1]; dirb = np.digitize(dd, np.quantile(dd, [.2, .4, .6, .8]))
for k in (0, 1):
    print(f't{k} per direction bin: ' + '  '.join(f'[n {np.mean(dirb == b):.2f} w {W[dirb == b, k].sum() / W[:, k].sum():.2f} mean_w(y) {(W[dirb == b, k] * y[dirb == b, k]).sum() / W[dirb == b, k].sum():+.3f} mean_w(p) {(W[dirb == b, k] * p[dirb == b, k]).sum() / W[dirb == b, k].sum():+.3f} mean(p) {p[dirb == b, k].mean():+.3f}]' for b in range(5)))
# in-sample additive correction by bin, and an affine-in-p-per-bin correction
out = p.copy()
for k in (0, 1):
    num = np.bincount(dirb, weights=W[:, k] * (y[:, k] - p[:, k]), minlength=5); den = np.bincount(dirb, weights=W[:, k], minlength=5); out[:, k] = p[:, k] + (num / den)[dirb]
print('in-sample additive bin correction:', round(wp(out) - b0, 5))
# the |y|-weighted mean of y given x is NOT what maximises weighted Pearson when weights depend on y?  check the readout identity on bins of p itself
for k in (0, 1):
    pb = np.digitize(p[:, k], np.quantile(p[:, k], np.linspace(0, 1, 11)[1:-1]))
    print(f't{k} deciles of p: ' + ' '.join(f'{(W[pb == b, k] * y[pb == b, k]).sum() / W[pb == b, k].sum():+.2f}/{(W[pb == b, k] * p[pb == b, k]).sum() / W[pb == b, k].sum():+.2f}' for b in range(10)) + '   (weighted mean y / weighted mean p)')
