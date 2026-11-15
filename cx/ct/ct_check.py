"""Production-level honest check on valid (cross-fitted teachers): old A teacher (MQUAF: r0 MQAF, else MQUF), old B teacher (MQUBF), WorldLOB3-HZ cross-fit members (w3xf).
Per regime x quiet cell scores, then compositions: old only, constant mixes, cell-conditional rule.  Plain and quiet-weighted (1x, 3x 300-999, 5x >= 1000)."""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
from common import *
O = '/dev/shm/cl_r/'; UN = np.array([.125, .241, .469, .657]); N = 1873
VX, VY = load('valid'); RV = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); VM[:, :WARM] = 0; yv = np.clip(np.asarray(VY[:]).astype(np.float32), -CLIP, CLIP)
fa = O + 'valid_age.npy'
if os.path.exists(fa): age = np.load(fa)
else:
    age = np.zeros((N, L), np.int32)
    for s in range(N):
        ev = np.asarray(VX[s])[:, 110].astype(np.float32) < -5; pos = np.arange(L); last = np.maximum.accumulate(np.where(ev, pos, -1)); age[s] = np.where(last >= 0, pos - last, 99999)
    np.save(fa, age)
cell = np.digitize(age, [20, 100, 300, 1000]).astype(np.int8); QW = np.where(age >= 1000, 5.0, np.where(age >= 300, 3.0, 1.0)).astype(np.float32)
A = np.load(O + 'valid_tchMQUAF.npy', mmap_mode='r'); B = np.load('/dev/shm/valid_tchMQUBF.npy', mmap_mode='r'); W3 = np.load(O + 'ct/valid_w3xf.npy', mmap_mode='r'); names = ['A', 'B', 'W3']; P = {'A': A, 'B': B, 'W3': W3}
def wc(p, y, ww):
    r = []
    for k in (0, 1):
        yy = y[..., k].astype(np.float64); pp = np.clip(p[..., k].astype(np.float64), -CLIP, CLIP); q = np.abs(yy) * ww; s = q.sum()
        if s <= 0: return np.nan
        my = (q * yy).sum() / s; mp = (q * pp).sum() / s; r.append((q * (yy - my) * (pp - mp)).sum() / np.sqrt((q * (yy - my) ** 2).sum() * (q * (pp - mp) ** 2).sum() + 1e-30))
    return float(np.mean(r))
BINS = ('0-20', '20-100', '100-300', '300-1000', '>=1000')
def build(T):      # T (4, 5, 3) weights over (A, B, W3)
    out = np.zeros((N, L, 2), np.float32)
    for s in range(N):
        X = np.stack([np.asarray(P[f][s]).astype(np.float32) for f in names], -1); out[s] = (X * T[RV[s]][cell[s]][:, None, :]).sum(-1)
    return out
def tab(d):
    T = np.zeros((4, 5, 3), np.float32)
    for r in range(4):
        for b in range(5): T[r, b] = d[r][b] if isinstance(d[r], list) else d[r]
    return T
a, b, w = np.eye(3, dtype=np.float32); 
print('--- per regime x cell (weight share | A | B | W3 | 50/50 old+W3), old = A for r0-r2, B for r3')
for r in range(4):
    s = RV == r; y = yv[s]; m = VM[s]; c = cell[s]; tot = (np.abs(y).mean(-1) * m).sum(); old = (A if r < 3 else B)
    pa = np.asarray(A[np.flatnonzero(s)]).astype(np.float32) if False else None
    Xa = np.stack([np.asarray(A[i]).astype(np.float32) for i in np.flatnonzero(s)]); Xb = np.stack([np.asarray(B[i]).astype(np.float32) for i in np.flatnonzero(s)]); Xw = np.stack([np.asarray(W3[i]).astype(np.float32) for i in np.flatnonzero(s)]); Xo = Xa if r < 3 else Xb
    for bi, bn in enumerate(BINS):
        ww = m * (c == bi); print(f'  r{r} {bn:9s} w {(np.abs(y).mean(-1) * ww).sum() / tot:.3f} | A {wc(Xa, y, ww):.4f} | B {wc(Xb, y, ww):.4f} | W3 {wc(Xw, y, ww):.4f} | old+W3 {wc(.5 * Xo + .5 * Xw, y, ww):.4f} | 65old+35W3 {wc(.65 * Xo + .35 * Xw, y, ww):.4f} | A+B {wc(.5 * Xa + .5 * Xb, y, ww):.4f}', flush=True)
    del Xa, Xb, Xw
C = {'old only (A | B on r3)': tab({0: a, 1: a, 2: a, 3: b}), 'const 50 old + 50 W3': tab({0: .5 * a + .5 * w, 1: .5 * a + .5 * w, 2: .5 * a + .5 * w, 3: .5 * b + .5 * w}),
     'r0 old; r1-3 50/50': tab({0: a, 1: .5 * a + .5 * w, 2: .5 * a + .5 * w, 3: .5 * b + .5 * w}),
     'RULE: r0 fresh 50/50, quiet old; r2,r3 quiet old-heavy': tab({0: [.5 * a + .5 * w] * 2 + [a] * 3, 1: .5 * a + .5 * w, 2: [.5 * a + .5 * w] * 3 + [a] * 2, 3: [.5 * b + .5 * w] * 3 + [.75 * b + .25 * w, b]}),
     'RULE2: as RULE but W3-heavier fresh (35/65)': tab({0: [.35 * a + .65 * w] * 2 + [a] * 3, 1: .35 * a + .65 * w, 2: [.35 * a + .65 * w] * 3 + [a] * 2, 3: [.35 * b + .65 * w] * 3 + [.75 * b + .25 * w, b]})}
cells = [('ALL', RV >= 0)] + [(f'r{k}', RV == k) for k in range(4)]; print(' ' * 58 + ' '.join(f'{n:>7s}' for n, _ in cells) + '  | quiet-w ' + ' '.join(f'{n:>7s}' for n, _ in cells))
for nm, T in C.items():
    p = build(T); print(f'{nm:<58s}' + ' '.join(f'{wc(p[c_], yv[c_], VM[c_]):7.4f}' for _, c_ in cells) + '  |         ' + ' '.join(f'{wc(p[c_], yv[c_], VM[c_] * QW[c_]):7.4f}' for _, c_ in cells), flush=True); del p
