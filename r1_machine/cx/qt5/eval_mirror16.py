"""Same check as eval_mirror.py, but the mirrored view is produced ON THE FLY from the fp16 arrays by mirror.MirrorT (as train.py --mirror exact would do)."""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
from common import *
from mirror import MirrorT
z = np.load(sys.argv[1]); I = z['idx']; XM32 = z['x']; names = sys.argv[2].split(','); VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:])[I]; yv = np.asarray(VY[I]).astype(np.float32); XO = np.asarray(VX[I]); MT = MirrorT().cuda()
U = np.load(D + 'valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)[I]
@torch.no_grad()
def run(m, X, mir):
    out = np.zeros((len(X), X.shape[1], 2), np.float32)
    for i in range(0, len(X), 16):
        x = torch.from_numpy(np.asarray(X[i:i + 16])).cuda().float(); rr = torch.from_numpy(rv[i:i + 16]).cuda()
        if mir: x = MT(x, rr).half().float()
        st = None; ps = []; m.feat.um.reg_r = rr
        for t in range(0, x.shape[1], 5000):
            with torch.autocast('cuda', dtype=torch.bfloat16): o, st = Net.forward(m, x[:, t:t + 5000], st)
            ps.append(o.float()[..., :2])
        out[i:i + 16] = torch.cat(ps, 1).cpu().numpy()
    return out
PO = 0; P16 = 0; P32 = 0
for n in names:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); cfg = dict(ck['cfg']); cfg.setdefault('qtd', 1); m = Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval()
    PO = PO + run(m, XO, False) / len(names); P16 = P16 + run(m, XO, True)[..., ::-1] / len(names); P32 = P32 + run(m, XM32, False)[..., ::-1] / len(names); del m; torch.cuda.empty_cache()
cells = [('ALL', np.ones(len(I), bool))] + [(f'r{k}', rv == k) for k in range(4)]; sc = lambda p: np.array([score(yv[s], np.ascontiguousarray(p[s]), VM[s])[0] for _, s in cells])
print(' ' * 44 + ' '.join(f'{n:>8s}' for n, _ in cells)); a = sc(PO)
for nm, p in (('original', PO), ('mirror from fp32 (reference), swapped', P32), ('mirror on the fly from fp16, swapped', P16), ('symmetrised with the fp32 mirror', (PO + P32) / 2), ('symmetrised with the fp16 mirror', (PO + P16) / 2)): print(f'{nm:<44s}' + ' '.join(f'{v:8.4f}' for v in sc(p)) + '   | diff ' + ' '.join(f'{v:+.4f}' for v in sc(p) - a))
