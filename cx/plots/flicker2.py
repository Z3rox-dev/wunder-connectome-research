"""Is the post-flicker collapse model confusion or inherent? Compare scored rows within 5 after (a) an i0 book flicker A-B-A, (b) an i0 price
event (a6 sentinel, col 110 < -5) without flicker, (c) both, (d) neither; report share, mean |y|, run share (|y|>=2 large tick), corr."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
P = sum(np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'].astype(np.float32) for s in (300, 400, 500, 600, 700, 800, 900, 1000)) / 8
rng = np.random.default_rng(0); ids = np.sort(rng.choice(len(U), 400, replace=False))
def near(e, n=5):
    o = np.zeros_like(e)
    for lag in range(n): o[lag:] |= e[:len(e) - lag]
    return o
rows = {k: [] for k in ('y', 'p', 'f', 'e', 'r', 'flk_ts')}
for i in ids:
    x = np.asarray(VX[i], np.float32); d = np.diff(x, axis=0); c = (np.abs(d[:, :44]) > 1e-4).any(1)
    f = np.zeros(len(x), bool); f[2:] = c[:-1] & c[1:] & (np.abs(x[2:, :44] - x[:-2, :44]) < 1e-4).all(1)
    ev = x[:, 110] < -5
    F, E = near(f), near(ev)
    m_ = np.asarray(VM[i]) > 0; m_[:99] = False
    for t in range(2):
        rows['y'].append(np.clip(VY[i][:, t][m_], -2, 2)); rows['p'].append(P[i, :, t][m_]); rows['f'].append(F[m_]); rows['e'].append(E[m_]); rows['r'].append(np.full(m_.sum(), reg[i]))
y, p, f, e, r = (np.concatenate(rows[k]) for k in ('y', 'p', 'f', 'e', 'r')); w = np.abs(y)
def wpc(s):
    y_, p_, w_ = y[s], np.clip(p[s], -2, 2), w[s]; S = w_.sum(); my, mp = (w_ * y_).sum() / S, (w_ * p_).sum() / S
    return (w_ * (y_ - my) * (p_ - mp)).sum() / np.sqrt((w_ * (y_ - my) ** 2).sum() * (w_ * (p_ - mp) ** 2).sum())
for g in range(4):
    R = r == g; print(f'== r{g}')
    for nm, s in (('flicker only', f & ~e), ('price event only', e & ~f), ('both', f & e), ('neither', ~f & ~e)):
        s = s & R
        if s.sum() < 200: print(f'  {nm:16s} n {s.sum()}'); continue
        print(f'  {nm:16s} share {s.sum() / R.sum():.3f} weight share {w[s].sum() / w[R].sum():.3f} mean|y| {w[s].mean():.3f} corr {wpc(s):.4f}')
