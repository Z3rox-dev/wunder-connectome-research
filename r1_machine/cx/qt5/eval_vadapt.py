"""11-11: per-sequence volume-scale ADAPTATION at test time (domain shift between periods).
Each sequence's book depth (decoded lots, log2 of the 10-level depth, per instrument) is compared with the TRAIN reference of its regime and all volumes of that instrument are rescaled by
c = 2^(alpha * (ref - stat)) before the model sees them (mirror.MirrorT.rescale).  stat from the whole sequence (upper bound), from the first 100 rows (causal: known before the first prediction) or the first 1000.
usage: python eval_vadapt.py NAME1,NAME2,.. [NSEQ per regime=150] [all|v2]      (solo-train models -> 'all' valid is out of period; in-period models -> 'v2')"""
import numpy as np, sys, os, torch
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
from common import *
from mirror import MirrorT
names = sys.argv[1].split(','); NS = int(sys.argv[2]) if len(sys.argv) > 2 else 150; SUB = sys.argv[3] if len(sys.argv) > 3 else 'all'
X, Y = load('train'); VX, VY = load('valid'); MT = MirrorT().cuda(); UN = np.array([.125, .241, .469, .657]); rs = np.random.RandomState(1)
RT = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - UN[None]), 1); RVA = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[:, None] - UN[None]), 1)
pool = splits()['v2'] if SUB == 'v2' else np.arange(1873)
I = np.sort(np.concatenate([rs.choice(pool[RVA[pool] == k], min(NS, int((RVA[pool] == k).sum())), replace=False) for k in range(4)])); rv = RVA[I]
VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:])[I]; yv = np.asarray(VY[I]).astype(np.float32); XO = np.asarray(VX[I])
@torch.no_grad()
def depth(x, rr):      # x (B,T,112) of ONE regime -> (B,T,2): log2 of the 10-level depth of i0 and of i1 (mean of the two sides)
    res = []
    for lo in (0, 52):
        bb = 0 if lo == 0 else 2; v = [(MT.dec(MT.wq[rr], x[..., lo + 22 + 11 * sd:lo + 33 + 11 * sd]) @ MT.VA[bb + sd])[..., MT.vidx[sd]] * MT.vsgn[sd] for sd in (0, 1)]
        res.append((v[0][..., 1:].abs().sum(-1).clamp(min=1).log2() + v[1][..., 1:].abs().sum(-1).clamp(min=1).log2()) / 2)
    return torch.stack(res, -1)
def seqstat(XX, idx, rr, rows):
    out = []
    for i in range(0, len(idx), 16): out.append(depth(torch.from_numpy(np.asarray(XX[idx[i:i + 16]])[:, rows]).cuda().float(), rr).median(1).values.cpu().numpy())
    return np.concatenate(out)
FULL = slice(100, None, 10); F100 = slice(0, 100); F1000 = slice(0, 1000, 2)
ref = np.zeros((4, 2)); sdr = np.zeros((4, 2)); S = {k: np.zeros((len(I), 2)) for k in ('full', 'f100', 'f1000')}
for k in range(4):
    tk = np.flatnonzero(RT == k); s = seqstat(X, np.sort(rs.choice(tk, 200, replace=False)), k, FULL); ref[k] = np.median(s, 0); sdr[k] = s.std(0)
    j = np.flatnonzero(rv == k)
    for nm, rows in (('full', FULL), ('f100', F100), ('f1000', F1000)): S[nm][j] = seqstat(VX, I[j], k, rows)
    d = S['full'][j] - ref[k]
    print(f'r{k}: train ref log2 depth i0 {ref[k,0]:.2f} (sd {sdr[k,0]:.2f}) i1 {ref[k,1]:.2f} (sd {sdr[k,1]:.2f}) | valid - ref: i0 mean {d[:,0].mean():+.2f} sd {d[:,0].std():.2f}, i1 mean {d[:,1].mean():+.2f} sd {d[:,1].std():.2f} | corr(full, first100) i0 {np.corrcoef(S["full"][j,0], S["f100"][j,0])[0,1]:.2f} i1 {np.corrcoef(S["full"][j,1], S["f100"][j,1])[0,1]:.2f}', flush=True)
def fac(nm, alpha): return np.clip(2.0 ** (alpha * (ref[rv] - S[nm])), 0.25, 4.0).astype(np.float32)
V = [('base', None), ('full a1.0', fac('full', 1.0)), ('global x0.7', np.full((len(I), 2), 0.7, np.float32)), ('first100 a1.0', fac('f100', 1.0)), ('full a0.5', fac('full', 0.5)), ('first1000 a1.0', fac('f1000', 1.0)),
     ('full a1.0 i0 only', np.stack([fac('full', 1.0)[:, 0], np.ones(len(I), np.float32)], 1)), ('full a1.0 i1 only', np.stack([np.ones(len(I), np.float32), fac('full', 1.0)[:, 1]], 1))]
MS = []
for n in names:
    ck = torch.load(f'runs/{n}.pt', weights_only=False); cfg = dict(ck['cfg']); cfg.setdefault('qtd', 1); m = Net(ck['dscale'], **cfg).cuda(); m.load_state_dict(ck['sd']); m.eval(); MS.append(m)
@torch.no_grad()
def run(c):      # the rescale does not depend on the model: done once per batch, then every model of the ensemble
    out = np.zeros((len(I), XO.shape[1], 2), np.float32)
    for i in range(0, len(I), 16):
        x = torch.from_numpy(XO[i:i + 16]).cuda().float(); rr = torch.from_numpy(rv[i:i + 16]).cuda()
        if c is not None: x = MT.rescale(x, rr, torch.from_numpy(c[i:i + 16]).cuda()).half().float()
        for m in MS:
            st = None; ps = []
            if getattr(m.feat, 'qtd', 0): m.feat.um.reg_r = rr
            for t in range(0, x.shape[1], 5000):
                with torch.autocast('cuda', dtype=torch.bfloat16): o, st = Net.forward(m, x[:, t:t + 5000], st)
                ps.append(o.float()[..., :2])
            out[i:i + 16] += torch.cat(ps, 1).cpu().numpy() / len(MS)
    return out
cells = [('ALL', np.ones(len(I), bool))] + [(f'r{k}', rv == k) for k in range(4)]; sc = lambda p: np.array([score(yv[s], np.ascontiguousarray(p[s]), VM[s])[0] for _, s in cells])
print(f'ensemble of {names} on {len(I)} valid sequences ({SUB})'); print(' ' * 22 + ' '.join(f'{n:>8s}' for n, _ in cells), flush=True); P = {}
for vn, c in V:
    pv = run(c)
    if vn == 'base': P['base'] = pv; a = sc(pv)
    print(f'{vn:<22s}' + ' '.join(f'{v:8.4f}' for v in sc(pv)) + '   | diff ' + ' '.join(f'{v:+.4f}' for v in sc(pv) - a), flush=True)
# idea 3: are out-of-distribution sequences (depth far from the train reference) predicted worse / over-confidently?
print('OOD check (base predictions): per regime, sequences by tercile of |z| of the i0 depth (z = (stat - train ref)/train sd): score, uncentered slope of y on p')
M = VM.copy(); M[:, :WARM] = False
for k in range(4):
    j = np.flatnonzero(rv == k); z = np.abs((S['full'][j, 0] - ref[k, 0]) / sdr[k, 0]); q = np.quantile(z, [1 / 3, 2 / 3]); row = f'r{k}: '
    for g, sel in enumerate((z <= q[0], (z > q[0]) & (z <= q[1]), z > q[1])):
        jj = j[sel]; sl = []
        for t in (0, 1):
            y = np.clip(yv[jj][..., t][M[jj]], -CLIP, CLIP).astype(np.float64); p = np.clip(P['base'][jj][..., t][M[jj]], -CLIP, CLIP).astype(np.float64); w = np.abs(y); sl.append((w * y * p).sum() / (w * p * p).sum())
        row += f'|z| tercile {g + 1} (mean {z[sel].mean():.2f}): score {score(yv[jj], np.ascontiguousarray(P["base"][jj]), VM[jj])[0]:.4f} slope {np.mean(sl):.3f}   '
    print(row)
