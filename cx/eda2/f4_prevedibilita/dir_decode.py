"""Linear decode of mid change and spread change at i0 quote-change events from the 22 price-col diffs.
Targets from labels: d(t0+t1) = -d spread; d(t0-t1)/2 = dP - d mid (dP = horizon shift noise). Fit on V1 seqs, test on V2 seqs."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import splits
D = '/workspace/cx/data/'
X = np.load(D + 'valid_x.npy', mmap_mode='r'); Y = np.load(D + 'valid_y.npy', mmap_mode='r'); U = np.load(D + 'valid_unit.npy')
sp = splits(); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
out = {}
for g in range(4):
    rows = {0: [], 1: []}
    for h, key in ((0, 'v1'), (1, 'v2')):
        ids = [s for s in sp[key] if reg[s] == g][:120]
        for s in ids:
            x = np.asarray(X[s], np.float32); y = np.asarray(Y[s], np.float32) / U[s]
            ev = np.flatnonzero(x[1:, 110] < -5) + 1
            dx = (x[ev, 0:22] - x[ev - 1, 0:22]); dy = y[ev] - y[ev - 1]
            rows[h].append(np.c_[dx, -(dy[:, 0] + dy[:, 1]), -(dy[:, 0] - dy[:, 1]) / 2])
    A, B = np.concatenate(rows[0]), np.concatenate(rows[1])
    r = {}
    for k, nm in ((22, 'dspread'), (23, 'dmid')):
        w = np.linalg.lstsq(np.c_[A[:, :22], np.ones(len(A))], A[:, k], rcond=None)[0]
        pr = np.c_[B[:, :22], np.ones(len(B))] @ w
        r[nm] = (np.corrcoef(pr, B[:, k])[0, 1], ((np.sign(pr) == np.sign(B[:, k])) & (B[:, k] != 0)).sum() / max((B[:, k] != 0).sum(), 1))
        out[(g, nm)] = w
    # mid change rounded distribution on V2
    print(f'regime {g}: n_ev V1 {len(A)} V2 {len(B)} | corr/sign-acc dspread {r["dspread"][0]:.3f}/{r["dspread"][1]:.3f}  dmid {r["dmid"][0]:.3f}/{r["dmid"][1]:.3f}', flush=True)
np.save('dir_w.npy', np.array([[out[(g, n)] for n in ('dspread', 'dmid')] for g in range(4)]))
