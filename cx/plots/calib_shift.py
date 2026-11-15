"""Does the optimal per-regime CALIBRATION (scale / offset of predictions) drift between periods?
Train-only models (no valid in training): train holdout = same period, all valid = new period (like the test).
For each tick regime r: global-metric gain from scaling regime-r predictions by s (others fixed) and from adding an offset b*sd_r;
plus |y|-weighted slope of y on p inside the regime (t0, t1). args: cached q_ names (with 'v' all-valid and 'h' holdout preds)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32)
yv = np.asarray(VY[:]).astype(np.float32); mv = VM * (np.arange(L) >= 99)
_, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = splits()['hold']
yh = np.asarray(Y[idh]).astype(np.float32); mh = np.asarray(PM[idh]).astype(np.float32) * (np.arange(L) >= 99)
R = np.array([0.125, 0.241, 0.469, 0.657])
rv = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - R[None]), 1); rh = np.argmin(np.abs(np.load(D + 'train_unit.npy')[idh][:, None] - R[None]), 1)
S = [0.8, 0.9, 1.0, 1.1, 1.2, 1.35]; B = [-0.1, -0.05, 0, 0.05, 0.1]
def slope(y, p, m):
    w = (np.abs(np.clip(y, -2, 2)) * m[..., None]).reshape(-1, 2); y = y.reshape(-1, 2); p = p.reshape(-1, 2); out = []
    for k in range(2):
        ww = w[:, k]; pm = (ww * p[:, k]).sum() / ww.sum(); ym = (ww * y[:, k]).sum() / ww.sum()
        out.append(float((ww * (p[:, k] - pm) * (y[:, k] - ym)).sum() / (ww * (p[:, k] - pm) ** 2).sum()))
    return out
for n in sys.argv[1:]:
    z = np.load(f'/dev/shm/q_{n}.npz')
    for tag, y, p, m, r in (('holdout (old period)', yh, z['h'].astype(np.float32), mh, rh), ('ALL valid (new period)', yv, z['v'].astype(np.float32), mv, rv)):
        base = score(y, p, m)[0]; print(f'{n} | {tag}: base {base:.5f} | regime seqs {np.bincount(r, minlength=4).tolist()}', flush=True)
        for g in range(4):
            sel = r == g; sd = float(np.sqrt((p[sel][m[sel] > 0] ** 2).mean()))
            gs = []
            for s in S:
                q = p.copy(); q[sel] *= s; gs.append(score(y, q, m)[0] - base)
            gb = []
            for b in B:
                q = p.copy(); q[sel] += b * sd; gb.append(score(y, q, m)[0] - base)
            sl = slope(y[sel], p[sel], m[sel])
            print(f'  r{g} scale ' + ' '.join(f'{s}:{d:+.5f}' for s, d in zip(S, gs)) + f' | best s {S[int(np.argmax(gs))]} | offset(sd) ' + ' '.join(f'{b:+}:{d:+.5f}' for b, d in zip(B, gb)) + f' | slope t0 {sl[0]:.3f} t1 {sl[1]:.3f}', flush=True)
