"""Expected effect of the mask probe: score package predictions (from run_pkg_valid.py) on V2 under the valid mask, all required rows,
unscored rows only, and mixtures 'valid mask + f of the zeroed (p<thr) rows'. python plots/probe_expect.py BASE.npy PROBE.npy"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
B = np.load(sys.argv[1], mmap_mode='r'); P = np.load(sys.argv[2], mmap_mode='r'); v2 = splits()['v2']
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
y = np.asarray(VY[v2])[:, 99:].astype(np.float64); m = np.asarray(VM[v2])[:, 99:].astype(np.float64)
b = np.asarray(B[v2])[:, 99:].astype(np.float64); p = np.asarray(P[v2])[:, 99:].astype(np.float64)
z = (p == 0).all(-1) & ~(b == 0).all(-1)        # rows zeroed by the probe
def wp(pr, w):
    o = []
    for t in range(2):
        yy = np.clip(y[..., t], -2, 2).ravel(); pp = np.clip(pr[..., t], -2, 2).ravel(); ww = np.abs(yy) * w.ravel(); s = ww.sum()
        my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
print(f'zeroed rows {z.mean():.3f}; scored rows among them {m[z].mean():.4f} (overall {m.mean():.4f})')
for nm, w in [('valid mask', m), ('all rows', np.ones_like(m)), ('unscored rows', 1 - m)] + [(f'valid mask + {f:.0%} density on zeroed rows', m + f * z) for f in (0.01, 0.02, 0.05, 0.1)]:
    sb, sp = wp(b, w), wp(p, w); print(f'{nm:40s} base {sb:.4f}  probe {sp:.4f}  drop {sb - sp:+.4f}')
