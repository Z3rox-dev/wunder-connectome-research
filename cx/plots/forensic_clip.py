"""Angle 1: information loss in our preprocessing. Clip rates of scaled diffs (dclip 5), unmix clamps, bf16/fp16 collapse of levels and diffs."""
import numpy as np, sys, torch
sys.path.insert(0, '/workspace/cx'); from common import *
X, _ = load('train'); sp = splits()
s = np.asarray(X[sp['fit'][:64]]).astype(np.float32); dstd = np.diff(s, axis=1).reshape(-1, NF).std(0); dscale = 1.0 / np.maximum(dstd, 1e-3)
V = np.load(D + 'valid_x.npy', mmap_mode='r'); ids = np.arange(0, 1873, 12)
x = torch.tensor(np.asarray(V[ids]).astype(np.float32)).cuda()
d = torch.diff(x, dim=1) * torch.tensor(dscale).cuda()
nz = d != 0
clip = (d.abs() > 5)
cr = (clip.sum((0, 1)).float() / nz.sum((0, 1)).clamp(min=1)).cpu().numpy()
print('dclip=5: fraction of NONZERO diffs clipped, per block:')
for nm, (a, b) in [('i0 px', (0, 22)), ('i0 vol', (22, 44)), ('i0 trd', (44, 52)), ('i1 px', (52, 74)), ('i1 vol', (74, 96)), ('i1 trd', (96, 104)), ('a0-a7', (104, 112))]:
    print(f'  {nm}: mean {cr[a:b].mean():.4f} max {cr[a:b].max():.4f} (col {a + cr[a:b].argmax()})')
print('  a-cols individually', np.round(cr[104:], 4))
# unmix clamp rates
from common import Unmix
um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))]).cuda()
with torch.no_grad():
    o = torch.cat([um(x[i:i + 1], x[i:i + 1, 0]) for i in range(len(ids))], 0)
# layout per block: s(11), ds(11), oh(11), oh*dom(11)
for bi in range(4):
    sb = o[..., bi * 44: bi * 44 + 11]; db = o[..., bi * 44 + 11: bi * 44 + 22]
    print(f'unmix block {bi}: |s| at clamp 5: {(sb.abs() >= 4.999).float().mean():.4f}; |ds| at clamp (nonzero ds): {((db.abs() >= 4.999) & (db != 0)).float().sum() / (db != 0).float().sum():.4f}')
# bf16 collapse at the first Linear: rows where a level change is invisible in bf16
xb = x.to(torch.bfloat16).float(); db16 = torch.diff(xb, dim=1) != 0; dz = torch.diff(x, dim=1) != 0
for nm, (a, b) in [('i0 vol', (22, 44)), ('i0 px', (0, 22)), ('a0-a7', (104, 112))]:
    inv = (dz[..., a:b] & ~db16[..., a:b]).float().sum() / dz[..., a:b].float().sum()
    print(f'bf16: fraction of (fp16-visible) level changes invisible after bf16 cast, {nm}: {inv:.3f}')
# saturation share in large tick
U = np.load(D + 'valid_unit.npy')[ids]; lt = torch.tensor(np.abs(U - .657) < .03).cuda()
sat = (x[..., 22:44].abs() > 2.3).any(-1)
print('large tick: rows with any i0 volume col |x|>2.3:', sat[lt].float().mean().item(), ' other regimes:', sat[~lt].float().mean().item())
