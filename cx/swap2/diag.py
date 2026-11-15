"""Quick diagnostic: do i0-only label members read the SWAPPED view (i1 as target) as in-distribution data?
Views: OLD (--swap v1: extras zeroed, a7=4), KEEP (i0's own timers left), NEW (rebuilt i1 timers). Target = labeler pseudo-labels of i1 (valid_swy).
References: real i0 view vs true labels, and vs labeler pseudo-labels of i0 (how much the pseudo-label noise alone costs)."""
import numpy as np, torch, sys
sys.path.insert(0, '/workspace/cx'); from common import *
import common
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); SWA = np.load(D + 'valid_swa.npy', mmap_mode='r')
SWY = np.load(D + 'valid_swy.npy', mmap_mode='r'); SWP = np.load(D + 'valid_swpm.npy', mmap_mode='r')
U = np.load(D + 'valid_unit.npy'); sp = splits(); idx = sp['v2'][::2]          # 468 sequences of V2
rv = np.argmin(np.abs(U[idx][:, None] - np.array([.125, .241, .469, .657])[None]), 1)
class View:
    def __init__(s, mode): s.mode = mode
    def __getitem__(s, k):
        x = np.asarray(VX[k])
        if s.mode == 'i0': return x
        o = np.concatenate([x[..., 52:104], x[..., 0:52], x[..., 104:]], -1)
        if s.mode == 'old': o[..., 104:] = 0; o[..., 111] = 4.0
        if s.mode == 'new': o[..., 109:111] = np.asarray(SWA[k])
        return o
sys.path.insert(0, '/workspace/cx/swap2')
from build_gpu_lab import lab       # labeler with overlapping windows
y_true = np.asarray(VY[idx]); m_true = np.asarray(VM[idx]).astype(np.float32); y_sw = np.asarray(SWY[idx]).astype(np.float32); pm_sw = np.asarray(SWP[idx]).astype(np.float32)
y_lab0 = np.concatenate([lab(torch.from_numpy(np.asarray(VX[idx[j:j + 32]])).cuda().float()[..., :52]).cpu().numpy() for j in range(0, len(idx), 32)])
pm0 = np.asarray(np.load(D + 'valid_pm_fromv2.npy', mmap_mode='r')[idx]).astype(np.float32)
def cells(y, p, w):
    out = [score(y, p, w)[0]] + [score(y[rv == r], p[rv == r], w[rv == r])[0] for r in range(4)]
    return ' '.join(f'{v:.4f}' for v in out)
print('                                   ALL     r0     r1     r2     r3   (weights = P(scored) of that view)')
for n in sys.argv[1:]:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval()
    P = {v: predict(m, View(v), idx, bs=32) for v in ('i0', 'old', 'keep', 'new')}
    print(n); print(' i0 view  vs true labels (true mask)', cells(y_true, P['i0'], m_true))
    print(' i0 view  vs labeler pseudo-labels   ', cells(y_lab0, P['i0'], pm0))
    for v in ('old', 'keep', 'new'): print(f' i1 {v:4s} vs labeler pseudo-labels   ', cells(y_sw, P[v], pm_sw), flush=True)
