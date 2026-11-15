"""Near/far mixture teacher, production version (11-10).  T = [ w * a_r * NEAR + (1 - w) * FAR ] / c_r,   w = clip(ca_r * P(rows-to-next-change <= t1) + cb_r * P(t1 < rows <= t2), 0, 1)
NEAR = mean of the near-change experts (--tdb members), FAR = an existing teacher file, P = mean gate of the hazard members (--hzt t1,t2), r = tick regime of the sequence;
c_r = rms(mix)/rms(FAR) on the scored valid rows of the regime, so that the amplitude of the teacher (and of its students) stays that of FAR.
usage: python mix_teacher3.py OUT FAR_SUFFIX NEAR1,NEAR2,.. GATE1,.. "ca,cb,a;ca,cb,a;ca,cb,a;ca,cb,a" [valid|all] [OUTDIR]
writes OUTDIR/{valid,train}_tch{OUT}.npy (float16); prints rms ratios and (meaningful only for models that never saw valid) the valid scores of FAR / MIX."""
import sys, os, numpy as np, torch
from common import *
out, farsuf, nears, gates = sys.argv[1], sys.argv[2], sys.argv[3].split(','), sys.argv[4].split(',')
co = np.array([[float(v) for v in c.split(',')] for c in sys.argv[5].split(';')], np.float32); assert co.shape == (4, 3)
what = sys.argv[6] if len(sys.argv) > 6 else 'all'; OD = (sys.argv[7].rstrip('/') + '/') if len(sys.argv) > 7 else D
X, Y = load('train'); VX, VY = load('valid'); UN = np.array([0.125, 0.241, 0.469, 0.657])
def ld(n):
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval(); return m
NM = [ld(n) for n in nears]; GM = [ld(n) for n in gates]; CO = torch.tensor(co).cuda()
def far_file(tag):
    for f in (f'/dev/shm/{tag}_tch{farsuf}.npy', D + f'{tag}_tch{farsuf}.npy'):
        if os.path.exists(f): return np.load(f, mmap_mode='r')
    raise FileNotFoundError(f'{tag}_tch{farsuf}')
@torch.no_grad()
def mix(XX, FAR, reg, idx):
    x = torch.from_numpy(np.asarray(XX[idx])).cuda().float(); pn = 0; g = 0
    for m in NM + GM:
        st = None; ps = []
        for t in range(0, L, 5000):
            with torch.autocast('cuda', dtype=torch.bfloat16): oo, st = Net.forward(m, x[:, t:t + 5000], st)
            ps.append(oo.float())
        oo = torch.cat(ps, 1)
        if getattr(m, 'hz', 0): g = g + oo[..., 2 + 2 * m.dist + m.hz * 2 * m.dist:].softmax(-1)
        else: pn = pn + oo[..., :2]
    pn = pn / len(NM); g = g / len(GM); c = CO[torch.from_numpy(reg[idx]).cuda()]
    w = (c[:, 0:1] * g[..., 0] + c[:, 1:2] * (g[..., 1] if g.shape[-1] > 2 else 0)).clamp(0, 1)[..., None]
    return w * c[:, 2:3, None] * pn + (1 - w) * torch.from_numpy(np.asarray(FAR[idx]).astype(np.float32)).cuda()
# valid pass (in memory), amplitude ratios, write
FARV = far_file('valid'); vreg = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1); mv = np.zeros((len(VX), L, 2), np.float32)
for i in range(0, len(VX), 32):
    idx = np.arange(i, min(i + 32, len(VX))); mv[idx] = mix(VX, FARV, vreg, idx).cpu().numpy()
VM = np.array(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); VM[:, :WARM] = False; fa = np.asarray(FARV[:]).astype(np.float32)
ratio = np.array([np.sqrt((mv[vreg == k][VM[vreg == k]] ** 2).mean() / (fa[vreg == k][VM[vreg == k]] ** 2).mean()) for k in range(4)], np.float32); print('rms ratio mix/FAR per regime', ratio.round(4), flush=True)
mv /= ratio[vreg][:, None, None]; np.save(OD + f'valid_tch{out}.npy', mv.astype(np.float16))
yv = np.asarray(VY[:]); cells = [('ALL', vreg >= 0)] + [(f'r{k}', vreg == k) for k in range(4)]
print('valid   ' + ' '.join(f'{n:>8s}' for n, _ in cells)); print('FAR     ' + ' '.join(f'{score(yv[s], fa[s], VM[s])[0]:8.4f}' for _, s in cells)); print('MIX     ' + ' '.join(f'{score(yv[s], mv[s], VM[s])[0]:8.4f}' for _, s in cells), flush=True)
if what == 'all':
    FART = far_file('train'); treg = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1); rt = torch.tensor(ratio).cuda()
    o = np.lib.format.open_memmap(OD + f'train_tch{out}.npy', mode='w+', dtype=np.float16, shape=(len(X), L, 2))
    for i in range(0, len(X), 32):
        idx = np.arange(i, min(i + 32, len(X))); o[idx] = (mix(X, FART, treg, idx) / rt[torch.from_numpy(treg[idx]).cuda()][:, None, None]).cpu().numpy().astype(np.float16)
        if i % 1280 == 0: print('train', i, flush=True)
    o.flush()
print('DONE')
