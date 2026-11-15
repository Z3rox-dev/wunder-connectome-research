"""Pooled-Pearson sensitivity to scaling the large-tick predictions (compare with site RT63: x0.9 -> -0.00105) and to regime-mix reweighting."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from plots.forensic_common import *
B = np.asarray(base()).astype(np.float32); Y = np.asarray(VY); M = np.asarray(VM).copy(); M[:, :99] = False
lt = REG == 3
base0 = score(Y, B, M)
for f in (0.8, 0.9, 1.1, 1.2):
    P = B.copy(); P[lt] *= f; print(f'large-tick x{f}: {score(Y, P, M) - base0:+.5f}')
# reweight sequences so the large tick has share s of the metric weight (via sequence duplication weights)
w_lt = (np.abs(np.clip(Y[lt], -2, 2)).sum(-1) * M[lt]).sum(); w_all = (np.abs(np.clip(Y, -2, 2)).sum(-1) * M).sum()
print('valid large-tick weight share', w_lt / w_all)
def wscore(P, sw):
    o = []
    for k in range(2):
        yy = np.clip(Y[..., k], -2, 2); pp = np.clip(P[..., k], -2, 2); ww = np.abs(yy) * M * sw[:, None]
        s = ww.sum(); my = (ww * yy).sum() / s; mp = (ww * pp).sum() / s
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
sh0 = w_lt / w_all
for s in (sh0, 0.55, 0.6, 0.65):
    a = s / (1 - s) * (1 - sh0) / sh0; sw = np.where(lt, a, 1.0)
    P9 = B.copy(); P9[lt] *= 0.9
    print(f'large-tick share {s:.3f}: score {wscore(B, sw):.4f}, x0.9 effect {wscore(P9, sw) - wscore(B, sw):+.5f}')
