"""Is the mirror lossless?  M(M(x)) vs x on valid sequences, per regime and block (CPU).  usage: python mm_check.py [nseq]"""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
from common import *
from mirror import MirrorT
torch.set_num_threads(2); VX, VY = load('valid'); MT = MirrorT(); ns = int(sys.argv[1]) if len(sys.argv) > 1 else 12
U = np.load(D + 'valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); r_ = np.random.RandomState(1)
BL = [('i0 px', 0, 22), ('i0 vol', 22, 44), ('i0 dp', 44, 48), ('i0 dv', 48, 52), ('i1 px', 52, 74), ('i1 vol', 74, 96), ('i1 dp', 96, 100), ('i1 dv', 100, 104)]
print('fraction of rows with max |z(MMx) - z(x)| above 0.02 / 0.1 / 0.5 inside the block   (x = valid arrays as loaded, dtype', np.asarray(VX[0:1]).dtype, ')')
for k in range(4):
    idx = np.sort(r_.choice(np.flatnonzero(rv == k), ns, replace=False)); x = torch.from_numpy(np.asarray(VX[idx])[:, ::3]).float(); r = torch.full((ns,), k)
    m1 = MT(x, r); m2 = MT(m1, r); d = (m2 - x).abs().numpy(); d1 = (m1.half().float() - m1).abs().numpy()
    print(f'r{k}: ' + ' | '.join(f'{n} {(d[..., a:b].max(-1) > .02).mean():.3f}/{(d[..., a:b].max(-1) > .1).mean():.3f}/{(d[..., a:b].max(-1) > .5).mean():.3f}' for n, a, b in BL), flush=True)
    # which columns of the volume block carry the damage, and is it tails?  rows where the ORIGINAL block has a column beyond |z| > 2.33 (extreme bins)
    for n, a, b in (BL[1], BL[0]):
        tail = (x[..., a:b].abs().numpy() > 2.326).any(-1); bad = d[..., a:b].max(-1) > .1; print(f'     {n}: rows with a column in an extreme bin {tail.mean():.3f}; bad rows inside those {bad[tail].mean() if tail.any() else 0:.3f}, outside {bad[~tail].mean():.4f}')
