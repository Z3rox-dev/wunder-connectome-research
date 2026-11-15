"""Does performance / calibration drift with step_in_seq (position in the 20,000-row window)? V2, model cache given; per regime group, per position bin: corr, slope of y on p, mean |y|."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); big = np.abs(U - 0.657) < 0.03
P = np.load(f'/dev/shm/q_{sys.argv[1]}.npz')['v'].astype(np.float32)
edges = [99, 2000, 5000, 8000, 11000, 14000, 17000, 20000]
for nm, ids in (('large', v2[big[v2]]), ('small', v2[~big[v2]])):
    y = np.clip(np.asarray(VY[ids]), -2, 2); p = np.clip(P[ids], -2, 2); m = VM[ids]
    print(nm)
    for a, b in zip(edges[:-1], edges[1:]):
        yy = y[:, a:b].reshape(-1, 2); pp = p[:, a:b].reshape(-1, 2); mm = m[:, a:b].reshape(-1) > 0; yy, pp = yy[mm], pp[mm]; out = []
        for t in range(2):
            w = np.abs(yy[:, t]); s = w.sum(); my, mp = (w * yy[:, t]).sum() / s, (w * pp[:, t]).sum() / s
            cov = (w * (yy[:, t] - my) * (pp[:, t] - mp)).sum(); vp = (w * (pp[:, t] - mp) ** 2).sum(); vy = (w * (yy[:, t] - my) ** 2).sum()
            out.append((cov / np.sqrt(vp * vy), cov / vp))
        print(f'  rows {a:5d}-{b:5d}: n {mm.sum():7d} corr {np.mean([o[0] for o in out]):.4f} slope {np.mean([o[1] for o in out]):.3f} mean|y| {np.abs(yy).mean():.3f}')
