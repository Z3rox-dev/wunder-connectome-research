"""Permutation importance of input groups, per tick regime (Q1 on valid)."""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import *
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); UV = np.load(D + 'valid_unit.npy')
ck = torch.load('/workspace/cx/runs/Q1.pt', weights_only=False); model = Net(ck['dscale'], **ck['cfg']).cuda().eval(); model.load_state_dict(ck['sd'])
G = [('i0 prezzi', list(range(0, 22))), ('i0 volumi', list(range(22, 44))), ('i0 scambi', list(range(44, 52))), ('i1 prezzi', list(range(52, 74))), ('i1 volumi', list(range(74, 96))), ('i1 scambi', list(range(96, 104))), ('tutto i1', list(range(52, 104))), ('a0,a1,a4', [104, 105, 108]), ('a2,a3', [106, 107]), ('a5', [109]), ('a6', [110]), ('a7', [111])]
for r, u in enumerate((0.125, 0.241, 0.469, 0.657)):
    idx = np.flatnonzero(np.abs(UV - u) < 0.03)[:120]; x = np.asarray(VX[idx], dtype=np.float32); y = np.asarray(VY[idx]); m = np.asarray(VM[idx])
    base = score(y, predict(model, x, np.arange(len(idx)), bs=24), m)[0]; out = []
    for nm, cols in G:
        xs = x.copy(); xs[:, :, cols] = np.roll(x[:, :, cols], 1, axis=0); out.append(f'{nm} -{base - score(y, predict(model, xs, np.arange(len(idx)), bs=24), m)[0]:.3f}')
    print(f'regime {r} (unit {u}) base {base:.4f}: ' + ' | '.join(out), flush=True)
