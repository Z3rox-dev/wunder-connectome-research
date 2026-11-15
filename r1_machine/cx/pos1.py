"""Does the POSITION inside the 20,000-row sequence matter?  (organisers: sequences are 'neighbourhoods of interesting market events')
per regime, by position bin: scored share, mean |y| on scored rows, i0 quote-change rate, honest model score and calibration slope (y on p), all valid (model: V2 only)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
X = np.load(D + 'valid_x.npy', mmap_mode='r'); Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); P = np.load(PRED + sys.argv[1] + '.npy', mmap_mode='r')
NBIN = 10; edges = np.linspace(0, L, NBIN + 1).astype(int)
for r in range(4):
    S = np.zeros((NBIN, 12)); v2 = set(int(s) for s in V2)
    for s in np.flatnonzero(RV == r):
        m = np.asarray(M[s]).copy(); m[:WARM] = False; y = np.clip(np.asarray(Y[s]).astype(np.float64), -2, 2); qc = np.asarray(X[s, :, 110]).astype(np.float32) < -5
        p = np.clip(np.asarray(P[s]).astype(np.float64), -2, 2) if s in v2 else None
        for b in range(NBIN):
            sl = slice(edges[b], edges[b + 1]); mm = m[sl]; yy = y[sl][mm]
            S[b, 0] += mm.size; S[b, 1] += mm.sum(); S[b, 2] += np.abs(yy).sum(); S[b, 3] += qc[sl].sum(); S[b, 4] += (np.abs(yy) > 1.5).sum()
            if p is not None and mm.any():
                pp = p[sl][mm]; w = np.abs(yy)
                S[b, 5] += w.sum(); S[b, 6] += (w * yy).sum(); S[b, 7] += (w * pp).sum(); S[b, 8] += (w * yy * yy).sum(); S[b, 9] += (w * pp * pp).sum(); S[b, 10] += (w * yy * pp).sum()
    print(f'\n== r{r}  position bin (x2000 rows):      ' + ' '.join(f'{b:7d}' for b in range(NBIN)))
    print('   scored share                     ' + ' '.join(f'{v:7.4f}' for v in S[:, 1] / S[:, 0]))
    print('   mean |y| on scored rows (x2)     ' + ' '.join(f'{v:7.4f}' for v in S[:, 2] / np.maximum(S[:, 1], 1)))
    print('   share of big labels (|y|>1.5)    ' + ' '.join(f'{v:7.4f}' for v in S[:, 4] / np.maximum(2 * S[:, 1], 1)))
    print('   i0 quote-change rate             ' + ' '.join(f'{v:7.4f}' for v in S[:, 3] / S[:, 0]))
    sc = []; sl_ = []
    for b in range(NBIN):
        s_, sy, sp, syy, spp, syp = S[b, 5:11]; cov = syp / s_ - sy * sp / s_ ** 2; vy = syy / s_ - (sy / s_) ** 2; vp_ = spp / s_ - (sp / s_) ** 2; sc.append(cov / np.sqrt(vy * vp_)); sl_.append(cov / vp_)
    print('   honest score (V2, both targets pooled) ' + ' '.join(f'{v:7.4f}' for v in sc))
    print('   slope of y on prediction         ' + ' '.join(f'{v:7.4f}' for v in sl_))
    print('   share of metric weight           ' + ' '.join(f'{v:7.4f}' for v in S[:, 5] / S[:, 5].sum()))
