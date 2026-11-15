"""Model-based check of the bid/ask mirror.  Same members on (a) the original sequences, (b) their mirrored copies (predictions swapped back: t0 <-> t1), (c) the symmetrised average.
If the mirror is faithful, (b) ~ (a) and (c) > (a) (free two-view ensemble).  usage: python eval_mirror.py MIR.npz NAME1,NAME2,..."""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
from common import *
z = np.load(sys.argv[1]); I = z['idx']; XM = z['x']; names = sys.argv[2].split(','); VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:])[I]; yv = np.asarray(VY[I]).astype(np.float32); XO = np.asarray(VX[I])
U = np.load(D + 'valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)[I]
@torch.no_grad()
def run(m, X):
    out = np.zeros((len(X), X.shape[1], 2), np.float32)
    for i in range(0, len(X), 16):
        x = torch.from_numpy(np.asarray(X[i:i + 16])).cuda().float(); st = None; ps = []; m.feat.um.reg_r = torch.from_numpy(rv[i:i + 16]).cuda()
        if getattr(m, 'rcond', 0): m.reg_r = m.feat.um.reg_r
        for t in range(0, x.shape[1], 5000):
            with torch.autocast('cuda', dtype=torch.bfloat16): o, st = Net.forward(m, x[:, t:t + 5000], st)
            ps.append(o.float()[..., :2])
        out[i:i + 16] = torch.cat(ps, 1).cpu().numpy()
    return out
PO = 0; PMr = 0
for n in names:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); cfg = dict(ck['cfg']); cfg.setdefault('qtd', 1); m = Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); assert not getattr(m, 'tick', 0)
    PO = PO + run(m, XO) / len(names); PMr = PMr + run(m, XM)[..., ::-1] / len(names); del m; torch.cuda.empty_cache()
cells = [('ALL', np.ones(len(I), bool))] + [(f'r{k}', rv == k) for k in range(4)]; sc = lambda p: [score(yv[s], p[s], VM[s])[0] for _, s in cells]
print(' ' * 34 + ' '.join(f'{n:>8s}' for n, _ in cells)); a = sc(PO); b = sc(np.ascontiguousarray(PMr)); c = sc((PO + PMr) / 2)
print(f'{"original":<34s}' + ' '.join(f'{v:8.4f}' for v in a)); print(f'{"mirrored input, swapped back":<34s}' + ' '.join(f'{v:8.4f}' for v in b)); print(f'{"symmetrised average":<34s}' + ' '.join(f'{v:8.4f}' for v in c))
print(f'{"mirrored - original":<34s}' + ' '.join(f'{v:+8.4f}' for v in np.array(b) - np.array(a))); print(f'{"symmetrised - original":<34s}' + ' '.join(f'{v:+8.4f}' for v in np.array(c) - np.array(a)))
print('corr(pred original, pred mirrored swapped) per regime:', [round(float(np.corrcoef(PO[rv == k][VM[rv == k]].ravel(), PMr[rv == k][VM[rv == k]].ravel())[0, 1]), 4) for k in range(4)])
