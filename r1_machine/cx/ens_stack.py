"""Local record attempt: uniform and stacked (non-negative weights fit on V1, tested on V2) ensembles of many models."""
import sys, os, numpy as np, torch
from scipy.optimize import nnls
from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); sp = splits(); yv = np.asarray(VY[:])
def get(n):
    f = f'/dev/shm/v_{n}.npy'
    if os.path.exists(f): return np.load(f, mmap_mode='r')
    g = f'/dev/shm/q_{n}.npz'
    if os.path.exists(g): v = np.load(g)['v']
    else:
        ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); v = predict(m, VX, np.arange(1873), bs=32).astype(np.float16); del m; torch.cuda.empty_cache()
    np.save(f, v.astype(np.float16)); return np.load(f, mmap_mode='r')
names = sys.argv[1:]; P = {}
for n in names:
    P[n] = get(n); print(f'{n:12s} valid {score(yv, np.asarray(P[n]).astype(np.float32), VM)[0]:.4f}  V2 {score(yv[sp["v2"]], np.asarray(P[n][sp["v2"]]).astype(np.float32), VM[sp["v2"]])[0]:.4f}', flush=True)
avg = sum(np.asarray(P[n]).astype(np.float32) for n in names) / len(names)
print(f'MEDIA UNIFORME di {len(names)}: valid {score(yv, avg, VM)[0]:.4f}  V1 {score(yv[sp["v1"]], avg[sp["v1"]], VM[sp["v1"]])[0]:.4f}  V2 {score(yv[sp["v2"]], avg[sp["v2"]], VM[sp["v2"]])[0]:.4f}')
m1 = VM[sp['v1']].copy(); m1[:, :99] = False; out = np.zeros((len(sp['v2']), L, 2), np.float32); wts = []
for t in (0, 1):
    y = np.clip(yv[sp['v1']][..., t][m1], -2, 2).astype(np.float64); w = np.sqrt(np.abs(y))
    A = np.stack([np.clip(np.asarray(P[n][sp['v1']][..., t]).astype(np.float32)[m1], -2, 2) for n in names], 1).astype(np.float64)
    A1 = np.c_[A, np.ones(len(A))]; c, _ = nnls(A1[:, :-1] * w[:, None], (y - 0) * w); wts.append(c)
    out[..., t] = sum(c[i] * np.asarray(P[n][sp['v2']][..., t]).astype(np.float32) for i, n in enumerate(names))
print('pesi t0:', {n: round(float(c), 2) for n, c in zip(names, wts[0]) if c > 0.005}); print('pesi t1:', {n: round(float(c), 2) for n, c in zip(names, wts[1]) if c > 0.005})
print(f'STACKING (pesi su V1) -> V2 {score(yv[sp["v2"]], out, VM[sp["v2"]])[0]:.4f}   (media uniforme V2 {score(yv[sp["v2"]], avg[sp["v2"]], VM[sp["v2"]])[0]:.4f})')
