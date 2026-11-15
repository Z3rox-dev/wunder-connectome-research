"""Near/far mixture teacher (11-10).  T = w * a * NEAR + (1 - w) * FAR,  w = clip(ca[r] * P(rows-to-next-change <= t1) + cb[r] * P(t1 < rows <= t2), 0, 1)
NEAR = mean of the near-change experts (label members trained with --tdb), FAR = an existing teacher file, P = mean gate of the hazard-mixture members (--hzt t1,t2), r = tick regime of the sequence.
usage: python mix_teacher2.py OUT FAR_SUFFIX NEAR1,NEAR2,.. GATE1,GATE2,.. "ca0,cb0;ca1,cb1;ca2,cb2;ca3,cb3" [a=1.2] [valid|all]
writes data/{valid,train}_tch{OUT}.npy (float16) and prints the valid scores of FAR / MIX per regime (solo-train models only: otherwise in-sample)."""
import sys, os, numpy as np, torch
from common import *
out, farsuf, nears, gates, coefs = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4].split(','), [tuple(float(v) for v in c.split(',')) for c in sys.argv[5].split(';')]
amp = float(sys.argv[6]) if len(sys.argv) > 6 else 1.2; what = sys.argv[7] if len(sys.argv) > 7 else 'all'
X, Y = load('train'); VX, VY = load('valid'); UN = np.array([0.125, 0.241, 0.469, 0.657])
def ld(n):
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval(); return m
NM = [ld(n) for n in nears]; GM = [ld(n) for n in gates]; CA = torch.tensor([c[0] for c in coefs]).cuda(); CB = torch.tensor([c[1] for c in coefs]).cuda()
def far_file(tag):
    for f in (f'/dev/shm/{tag}_tch{farsuf}.npy', D + f'{tag}_tch{farsuf}.npy'):
        if os.path.exists(f): return np.load(f, mmap_mode='r')
    raise FileNotFoundError(farsuf)
@torch.no_grad()
def run(tag, XX, unit):
    FAR = far_file(tag); reg = np.argmin(np.abs(unit[:, None] - UN[None]), 1)
    o = np.lib.format.open_memmap(D + f'{tag}_tch{out}.npy', mode='w+', dtype=np.float16, shape=(len(XX), L, 2))
    for i in range(0, len(XX), 32):
        idx = np.arange(i, min(i + 32, len(XX))); x = torch.from_numpy(np.asarray(XX[idx])).cuda().float(); pn = 0; g = 0
        for m in NM + GM:
            st = None; ps = []
            for t in range(0, L, 5000):
                with torch.autocast('cuda', dtype=torch.bfloat16): oo, st = Net.forward(m, x[:, t:t + 5000], st)
                ps.append(oo.float())
            oo = torch.cat(ps, 1)
            if getattr(m, 'hz', 0): g = g + oo[..., 2 + 2 * m.dist + m.hz * 2 * m.dist:].softmax(-1)
            else: pn = pn + oo[..., :2]
        pn = pn / len(NM); g = g / len(GM); r = torch.from_numpy(reg[idx]).cuda()
        w = (CA[r][:, None] * g[..., 0] + CB[r][:, None] * (g[..., 1] if g.shape[-1] > 2 else 0)).clamp(0, 1)[..., None]
        far = torch.from_numpy(np.asarray(FAR[idx]).astype(np.float32)).cuda()
        o[idx] = (w * amp * pn + (1 - w) * far).cpu().numpy().astype(np.float16)
        if i % 640 == 0: print(tag, i, flush=True)
    o.flush(); return o, FAR, reg
o, FAR, reg = run('valid', VX, np.load(D + 'valid_unit.npy'))
VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); yv = np.asarray(VY[:]); cells = [('ALL', reg >= 0)] + [(f'r{k}', reg == k) for k in range(4)]
print('valid   ' + ' '.join(f'{n:>8s}' for n, _ in cells)); fa = np.asarray(FAR[:]).astype(np.float32); mx = np.asarray(o[:]).astype(np.float32)
print('FAR     ' + ' '.join(f'{score(yv[s], fa[s], VM[s])[0]:8.4f}' for _, s in cells)); print('MIX     ' + ' '.join(f'{score(yv[s], mx[s], VM[s])[0]:8.4f}' for _, s in cells), flush=True)
if what == 'all': run('train', X, np.load(D + 'train_unit.npy'))
print('DONE')
