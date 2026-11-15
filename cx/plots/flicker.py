"""User hypothesis: fragmented information / noisy rows. (1) flicker A->B->A in i0/i1 blocks, (2) periodicity of change rows (row index mod k,
gap distribution), (3) model quality right after flickers vs elsewhere (8 LE8T train-only ensemble, all valid, scored rows)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
P = sum(np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'].astype(np.float32) for s in (300, 400, 500, 600, 700, 800, 900, 1000)) / 8
rng = np.random.default_rng(0); ids = np.sort(rng.choice(len(U), 300, replace=False))
B = {'i0 book': slice(0, 44), 'i0 trades': slice(44, 52), 'i1 book': slice(52, 96), 'a-cols': slice(104, 112)}
fl = {k: [] for k in B}; ch = {k: [] for k in B}; gaps = []; mods = np.zeros(6); tot = 0
yy, pp, ww, ff, rr = [], [], [], [], []
for i in ids:
    x = np.asarray(VX[i], np.float32); d = np.diff(x, axis=0)
    for k, s in B.items():
        c = (np.abs(d[:, s]) > 1e-4).any(1)                                   # row t+1 differs from row t
        f = c[:-1] & c[1:] & (np.abs(x[2:, s] - x[:-2, s]) < 1e-4).all(1)    # t+2 == t, t+1 != t  (A B A)
        ch[k].append(c.mean()); fl[k].append(f.sum() / max(c.sum(), 1))
    c0 = np.flatnonzero((np.abs(d[:, :44]) > 1e-4).any(1)); gaps.append(np.diff(c0))
    for m in range(2, 6): mods[m] += np.std(np.bincount(c0 % m, minlength=m) / len(c0))
    c = (np.abs(d[:, :44]) > 1e-4).any(1); f = np.zeros(len(x), bool); f[2:] = c[:-1] & c[1:] & (np.abs(x[2:, :44] - x[:-2, :44]) < 1e-4).all(1)
    after = np.zeros(len(x), bool)
    for lag in range(0, 5): after[lag:] |= f[:len(x) - lag]               # rows 0..4 after a completed flicker
    m_ = np.asarray(VM[i]) > 0; m_[:99] = False
    for t in range(2):
        yy.append(np.clip(VY[i][:, t][m_], -2, 2)); pp.append(P[i, :, t][m_]); ff.append(after[m_]); rr.append(np.full(m_.sum(), reg[i]))
for k in B: print(f'{k:10s} rows changing {np.mean(ch[k]):.3f}  flicker share of changes {np.mean(fl[k]):.4f}')
g = np.concatenate(gaps); print('i0 book gap between changes: pct', np.percentile(g, [10, 25, 50, 75, 90]).round(1), ' share gap==1/2/3', [(g == q).mean().round(3) for q in (1, 2, 3)])
print('periodicity (std of change share by row mod m; ~0 = none):', {m: round(mods[m] / len(ids), 4) for m in range(2, 6)})
yy, pp, ff, rr = map(np.concatenate, (yy, pp, ff, rr)); ww = np.abs(yy)
def wpc(s):
    y_, p_, w_ = yy[s], np.clip(pp[s], -2, 2), ww[s]; S = w_.sum(); my, mp = (w_ * y_).sum() / S, (w_ * p_).sum() / S
    return (w_ * (y_ - my) * (p_ - mp)).sum() / np.sqrt((w_ * (y_ - my) ** 2).sum() * (w_ * (p_ - mp) ** 2).sum())
for r in range(4):
    a = (rr == r) & ff; b = (rr == r) & ~ff
    print(f'r{r}: scored rows within 5 after an i0 flicker {a.mean() / (rr == r).mean():.3f} of regime | corr after-flicker {wpc(a):.4f} vs other {wpc(b):.4f}')
