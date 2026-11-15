"""UPPER BOUND of test-time online adaptation: per sequence, an online weighted ridge (forgetting factor lam) maps features
[p0, p1, 1] -> y_t (separately for t0/t1), fitted only on rows whose TRUE label is known with delay D (rows <= t-D), all rows used for
fitting with weights |y|; prediction p' = blend. Base = train-only LE8T x8 ensemble on all valid (new period). Metric = pooled WP on scored rows."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
fs = [f'/dev/shm/q_LE8T_s{s}.npz' for s in (300, 400, 500, 600, 700, 800, 900, 1000)]
P = sum(np.load(f)['v'].astype(np.float32) for f in fs) / len(fs)          # (S, L, 2)
S = P.shape[0]; ids = np.arange(0, S, int(sys.argv[1]) if len(sys.argv) > 1 else 1)
y = np.clip(np.asarray(VY[ids]).astype(np.float32), -2, 2); m = np.asarray(VM[ids]).astype(np.float32); P = P[ids]
def wp(pr):
    o = []
    for t in range(2):
        sel = m[:, 99:] > 0; yy = y[:, 99:, t][sel]; pp = np.clip(pr[:, 99:, t][sel], -2, 2); ww = np.abs(yy); s = ww.sum()
        my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s; o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
base = wp(P); print('base', round(base, 5), 'seqs', len(ids), flush=True)
def run(Dl, lam, ridge):
    out = P.copy(); Ls = P.shape[1]
    for i in range(len(ids)):
        F = np.stack([P[i, :, 0], P[i, :, 1], np.ones(Ls, np.float32)], 1).astype(np.float64)    # (L,3)
        for t in range(2):
            A = np.eye(3) * ridge; b = np.zeros(3); b[t] = ridge          # prior: identity map p_t -> y_t
            yt = y[i, :, t].astype(np.float64); w = np.abs(yt)
            for r in range(Ls):
                k = r - Dl
                if k >= 0:
                    A *= lam; b *= lam; A += w[k] * np.outer(F[k], F[k]); b += w[k] * F[k] * yt[k]
                    A += (1 - lam) * ridge * np.eye(3); b[t] += (1 - lam) * ridge
                if r >= 99 and r % 1 == 0:
                    out[i, r, t] = F[r] @ np.linalg.solve(A, b)
    return out
for Dl in (50, 200, 1000):
    for lam, ridge in ((0.9995, 50.0), (0.999, 20.0)):
        o = run(Dl, lam, ridge); print(f'D {Dl} lam {lam} ridge {ridge}: {wp(o):.5f} delta {wp(o) - base:+.5f}', flush=True)
