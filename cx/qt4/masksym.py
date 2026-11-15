"""Is the scoring mask asymmetric between t0 and t1?  valid, per regime: P(scored | t0 condition) vs P(scored | t1 same condition); per-sequence sign consistency of mean(t0 - t1) on scored rows."""
import numpy as np
UN = np.array([.125, .241, .469, .657]); u = np.load('/workspace/cx/data/valid_unit.npy'); rg = np.argmin(np.abs(u[:, None] - UN[None]), 1)
Y = np.load('/workspace/cx/data/valid_y.npy', mmap_mode='r'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r')
for r in range(4):
    idx = np.flatnonzero(rg == r); C = {}; sgn = []
    for s in idx[::2]:
        y = np.asarray(Y[s, 99:], np.float64) / u[s]; m = np.asarray(M[s, 99:]).astype(bool)
        for nm, c0, c1 in (('==0', y[:, 0] == 0, y[:, 1] == 0), ('>0', y[:, 0] > 0, y[:, 1] > 0), ('<0', y[:, 0] < 0, y[:, 1] < 0), ('<=-2', y[:, 0] <= -2, y[:, 1] <= -2), ('>=2', y[:, 0] >= 2, y[:, 1] >= 2)):
            a = C.setdefault(nm, np.zeros(4)); a += [m[c0].sum(), c0.sum(), m[c1].sum(), c1.sum()]
        if m.sum() > 50: sgn.append(np.mean(y[m, 0] - y[m, 1]))
    sgn = np.array(sgn)
    print(f'r{r}: ' + ' | '.join(f't0{k}: P(scored) {v[0] / v[1]:.4f} vs t1{k}: {v[2] / v[3]:.4f}' for k, v in C.items()) + f' || seqs with mean(t0-t1) < 0 on scored rows: {np.mean(sgn < 0):.3f} of {len(sgn)}', flush=True)
