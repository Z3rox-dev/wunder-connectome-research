"""Cold-start cost: for valid->valid chained windows (i -> j, j in V2), score j's rows with a COLD state (normal) vs WARM state (model first runs through i)."""
import numpy as np, sys, torch
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.neighbors import NearestNeighbors
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); v2 = set(splits()['v2'].tolist())
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
cols = list(range(0, 104)) + [106, 107]
F = np.asarray(VX[:, 0, cols], np.float32); Lr = np.asarray(VX[:, -1, cols], np.float32)
d, j = NearestNeighbors(n_neighbors=2).fit(F).kneighbors(Lr)
pairs = [(i, j[i, 0]) for i in range(len(Lr)) if d[i, 0] < 1.0 and j[i, 0] != i and j[i, 0] in v2]
print('links into V2:', len(pairs), ' large tick:', sum(reg[b] == 3 for a, b in pairs), flush=True)
def run(m, x, st=None, ch=5000):
    ps = []
    for t in range(0, x.shape[1], ch):
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): o, st = m(x[:, t:t + ch], st)
        ps.append(o.float()[..., :2])
    return torch.cat(ps, 1).cpu().numpy(), st
res = {}
for name in sys.argv[1:]:
    ck = torch.load(f'runs/{name}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval()
    cold, warm = {}, {}
    for k in range(0, len(pairs), 8):
        pp = pairs[k:k + 8]; xa = torch.from_numpy(np.asarray(VX[[a for a, b in pp]])).cuda().float(); xb = torch.from_numpy(np.asarray(VX[[b for a, b in pp]])).cuda().float()
        c, _ = run(m, xb); _, st = run(m, xa); w, _ = run(m, xb, st)
        for q, (a, b) in enumerate(pp): cold[b] = c[q]; warm[b] = w[q]
    res[name] = (cold, warm); print(name, 'done', flush=True)
def sc(y, p):
    o = []
    for t in range(2):
        yy, qq = y[:, t], p[:, t]; w = np.abs(yy); sw = w.sum(); my, mq = (w * yy).sum() / sw, (w * qq).sum() / sw
        o.append((w * (yy - my) * (qq - mq)).sum() / np.sqrt((w * (yy - my) ** 2).sum() * (w * (qq - mq) ** 2).sum()))
    return np.mean(o)
bins = [(99, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 20000), (99, 20000)]
for name, (cold, warm) in res.items():
    for grp, sel in (('small', lambda b: reg[b] < 3), ('large', lambda b: reg[b] == 3)):
        js = [b for a, b in pairs if sel(b)]; line = f'{name:14s} {grp:5s} n{len(js):3d} '
        for lo, hi in bins:
            Y, C, W = [], [], []
            for b in js:
                kk = (VM[b] * (np.arange(L) >= 99)) > 0; kk[:lo] = False; kk[hi:] = False
                Y.append(np.clip(np.asarray(VY[b], np.float32)[kk], -2, 2)); C.append(np.clip(cold[b][kk], -2, 2)); W.append(np.clip(warm[b][kk], -2, 2))
            y = np.concatenate(Y); line += f' {lo}-{hi}: {sc(y, np.concatenate(C)):.3f}->{sc(y, np.concatenate(W)):.3f}'
        print(line)
