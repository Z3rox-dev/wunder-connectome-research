"""Sensitivity of the GLOBAL V2 score to the relative scale of the large-tick (B) predictions: routed A (small ticks) + k * B (large tick)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); big = np.abs(U - 0.657) < 0.03
ld = lambda spec: sum(np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in spec.split('+')) / len(spec.split('+'))
PA, PB = ld(sys.argv[1]), ld(sys.argv[2])
ys, pa, pb, ws, isb = [], [], [], [], []
for i in v2:
    m = VM[i] * (np.arange(L) >= 99); k = m > 0; ys.append(np.asarray(VY[i], np.float32)[k]); ws.append(m[k]); isb.append(np.full(k.sum(), big[i]))
    pa.append(PA[i][k]); pb.append(PB[i][k])
y, w, b = np.concatenate(ys), np.concatenate(ws), np.concatenate(isb); pA, pB = np.concatenate(pa), np.concatenate(pb)
def wp(p):
    o = []
    for t in range(2):
        yy = np.clip(y[:, t], -2, 2); pp = np.clip(p[:, t], -2, 2); ww = np.abs(yy) * w; s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
for kk in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5):
    p = np.where(b[:, None], kk * pB, pA); print(f'B scale {kk:.1f}: V2 {wp(p):.4f}', flush=True)
