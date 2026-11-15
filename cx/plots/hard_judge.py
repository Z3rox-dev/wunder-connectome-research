"""Compare REF vs NEW ensembles (train-only, all valid) on all sequences and on the hardest half per regime; hardness = per-sequence
weighted corr of an INDEPENDENT ensemble (LE8T s300-600)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
y = np.clip(np.asarray(VY)[:, 99:].astype(np.float32), -2, 2); m = np.asarray(VM)[:, 99:] > 0
ld = lambda fs: sum(np.load(f)['v'][:, 99:].astype(np.float32) for f in fs) / len(fs)
H = ld([f'/dev/shm/q_LE8T_s{s}.npz' for s in (300, 400, 500, 600)])
def wpc(yy, pp):
    ww = np.abs(yy); S = ww.sum()
    if S == 0: return np.nan
    my, mp = (ww * yy).sum() / S, (ww * pp).sum() / S; d = np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum())
    return (ww * (yy - my) * (pp - mp)).sum() / d if d > 0 else np.nan
sc = np.array([np.nanmean([wpc(y[i, :, t][m[i]], np.clip(H[i, :, t][m[i]], -2, 2)) for t in range(2)]) for i in range(len(U))])
hard = np.zeros(len(U), bool)
for g in range(4):
    i = np.flatnonzero(reg == g); hard[i[sc[i] <= np.nanmedian(sc[i])]] = True
def wp(P, ids):
    o = []
    for t in range(2):
        sel = m[ids]; o.append(wpc(y[ids][..., t][sel], np.clip(P[ids][..., t][sel], -2, 2)))
    return np.mean(o)
R = ld(sys.argv[1].split(','))
for a in sys.argv[2:]:
    nm, fs = a.split('='); N = ld(fs.split(','))
    out = []
    for lab, ids in [('ALL', np.arange(len(U))), ('HARD', np.flatnonzero(hard)), ('EASY', np.flatnonzero(~hard))] + [(f'HARD r{g}', np.flatnonzero(hard & (reg == g))) for g in range(4)]:
        out.append(f'{lab} {wp(N, ids) - wp(R, ids):+.4f}')
    print(nm, ' | '.join(out), flush=True)
