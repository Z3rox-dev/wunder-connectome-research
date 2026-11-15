"""11-10: teacher = (1 - ALPHA) * FAR + ALPHA * mean(new members with the exact volume decode), amplitude normalised per regime to FAR's rms on the scored valid rows.
usage: CX_QTD=1 python mix_qtd.py OUT FAR_SUFFIX M1,M2,.. ALPHA all|valid [OUTDIR]            (members that saw the rows: main-stage teacher)
       CX_QTD=1 python mix_qtd.py OUT FAR_SUFFIX MV1,MV2,..:MW1,MW2,.. ALPHA xfit [OUTDIR]     (valid only, cross-fitted: V2 rows from the MV members (train+V1), V1 rows from the MW members (train+V2))
writes OUTDIR/{valid,train}_tch{OUT}.npy (float16) and prints the valid scores of FAR / NEW / MIX (meaningful only for members that never saw the rows)."""
import sys, os, numpy as np, torch
from common import *
out, farsuf, mem, alpha = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]); what = sys.argv[5] if len(sys.argv) > 5 else 'all'; OD = (sys.argv[6].rstrip('/') + '/') if len(sys.argv) > 6 else D
X, Y = load('train'); VX, VY = load('valid'); UN = np.array([0.125, 0.241, 0.469, 0.657]); sp = splits()
def ld(n):
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval(); assert m.feat.qtd, n; return m
MIRT = None
if os.environ.get('CX_MIRTCH', '0') == '1':
    from mirror import MirrorT; MIRT = MirrorT().cuda(); print('two-view (mirror) teacher', flush=True)
def far_file(tag):
    for f in (f'/dev/shm/{tag}_tch{farsuf}.npy', D + f'{tag}_tch{farsuf}.npy'):
        if os.path.exists(f): return np.load(f, mmap_mode='r')
    raise FileNotFoundError(f'{tag}_tch{farsuf}')
@torch.no_grad()
def newp(XX, models, reg, idx):
    x = torch.from_numpy(np.asarray(XX[idx])).cuda().float(); r = torch.from_numpy(reg[idx]).cuda(); pn = 0
    views = [(x, False)] + ([(MIRT(x, r).half().float(), True)] if MIRT is not None else [])          # CX_MIRTCH=1: two-view teacher (original + bid/ask mirror, outputs swapped back)
    for xv, flip in views:
        for m in models:
            m.feat.um.reg_r = r; st = None; ps = []
            for t in range(0, L, 5000):
                with torch.autocast('cuda', dtype=torch.bfloat16): oo, st = Net.forward(m, xv[:, t:t + 5000], st)
                ps.append(oo[..., :2].float())
            ps = torch.cat(ps, 1); pn = pn + (ps.flip(-1) if flip else ps)
    return pn / (len(models) * len(views))
FARV = far_file('valid'); vreg = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1); nv = np.zeros((len(VX), L, 2), np.float32)
if what == 'xfit':
    MV, MW = [[ld(n) for n in g.split(',')] for g in mem.split(':')]; isv2 = np.zeros(len(VX), bool); isv2[sp['v2']] = True
    for part, models in ((np.flatnonzero(isv2), MV), (np.flatnonzero(~isv2), MW)):
        for i in range(0, len(part), 32): idx = part[i:i + 32]; nv[idx] = newp(VX, models, vreg, idx).cpu().numpy()
else:
    MS = [ld(n) for n in mem.split(',')]
    for i in range(0, len(VX), 32): idx = np.arange(i, min(i + 32, len(VX))); nv[idx] = newp(VX, MS, vreg, idx).cpu().numpy()
VM = np.array(np.load(D + 'valid_m.npy', mmap_mode='r')[:]); VM[:, :WARM] = False; fa = np.asarray(FARV[:]).astype(np.float32)
rms = lambda v, k: np.sqrt((v[vreg == k][VM[vreg == k]] ** 2).mean())
an = np.array([rms(fa, k) / rms(nv, k) for k in range(4)], np.float32); mv = (1 - alpha) * fa + alpha * an[vreg][:, None, None] * nv        # NEW rescaled to FAR's amplitude before mixing
ratio = np.array([rms(mv, k) / rms(fa, k) for k in range(4)], np.float32); mv /= ratio[vreg][:, None, None]; print('amplitude FAR/NEW per regime', an.round(4), '| rms ratio mix/FAR', ratio.round(4), flush=True)
np.save(OD + f'valid_tch{out}.npy', mv.astype(np.float16))
yv = np.asarray(VY[:]); cells = [('ALL', vreg >= 0)] + [(f'r{k}', vreg == k) for k in range(4)]
print('valid   ' + ' '.join(f'{n:>8s}' for n, _ in cells))
for nm, v in (('FAR', fa), ('NEW', nv), ('MIX', mv)): print(f'{nm:8s}' + ' '.join(f'{score(yv[s], v[s], VM[s])[0]:8.4f}' for _, s in cells), flush=True)
if what == 'all':
    FART = far_file('train'); treg = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1); ant = torch.tensor(an).cuda(); rt = torch.tensor(ratio).cuda()
    o = np.lib.format.open_memmap(OD + f'train_tch{out}.npy', mode='w+', dtype=np.float16, shape=(len(X), L, 2))
    for i in range(0, len(X), 32):
        idx = np.arange(i, min(i + 32, len(X))); r = torch.from_numpy(treg[idx]).cuda()
        t = ((1 - alpha) * torch.from_numpy(np.asarray(FART[idx]).astype(np.float32)).cuda() + alpha * ant[r][:, None, None] * newp(X, MS, treg, idx)) / rt[r][:, None, None]
        o[idx] = t.cpu().numpy().astype(np.float16)
        if i % 1600 == 0: print('train', i, flush=True)
    o.flush()
print('MIXQ_DONE', flush=True)
