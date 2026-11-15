"""PER-REGIME READOUT: the categorical head's point prediction E[|y|y]/E[|y|] uses bin means m1/m0 pooled over all tick regimes
(e.g. the (-0.7,-0.45] bin mixes 1 tick of .469 and .657, 2 ticks of .241, 4-5 ticks of .125). Same bin probabilities, bin means
recomputed per regime from TRAIN labels (unweighted, or weighted by the predicted scoring mask) -> V2 score, routed proxy
(VAkr for small ticks, VAlx for the large tick). No retraining."""
import numpy as np, sys, torch
sys.path.insert(0, '/workspace/cx'); from common import *
S = splits(); v2 = S['v2']; fit = S['fit']
TX, TY = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
R = np.array([0.125, 0.241, 0.469, 0.657])
rt = np.argmin(np.abs(np.load(D + 'train_unit.npy')[:, None] - R[None]), 1); rv = np.argmin(np.abs(np.load(D + 'valid_unit.npy')[v2][:, None] - R[None]), 1)
edges = torch.tensor(EDGES); NB = len(EDGES) + 1
def bin_means(ids, weighted):
    m1 = np.zeros((2, NB)); m0 = np.zeros((2, NB)); c = np.zeros((2, NB))
    for i in ids:
        y = torch.from_numpy(np.asarray(TY[i, 99:]).astype(np.float32)).clamp(-2, 2); w = torch.from_numpy(np.asarray(PM[i, 99:]).astype(np.float32)) if weighted else torch.ones(len(y))
        for k in range(2):
            b = torch.bucketize(y[:, k].contiguous(), edges)
            c[k] += torch.bincount(b, weights=w, minlength=NB).numpy(); m1[k] += torch.bincount(b, weights=w * y[:, k].abs() * y[:, k], minlength=NB).numpy(); m0[k] += torch.bincount(b, weights=w * y[:, k].abs(), minlength=NB).numpy()
    return m1 / np.maximum(c, 1e-9), m0 / np.maximum(c, 1e-9), c
rng = np.random.default_rng(0); TAB = {}
for wtd in (0, 1):
    for g in range(4):
        ids = rng.choice(fit[rt[fit] == g], 300, replace=False)
        TAB[(wtd, g)] = bin_means(ids, wtd)
    a1, a0, c = TAB[(wtd, 3)]; print(f'weighted={wtd} large-tick t0 bin m1/m0 (= value of the bin):', np.round(a1[0] / np.maximum(a0[0], 1e-9), 3).tolist(), flush=True)
def model(n):
    ck = torch.load(f'runs/{n}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda(); m.load_state_dict(ck['sd']); m.eval(); return m
y = np.asarray(VY[v2]).astype(np.float32); ms = np.asarray(VM[v2]).astype(np.float32) * (np.arange(L) >= 99)
for pair in (('VAkr_s96', 'VAlx_s96'), ('VAkr_s197', 'VAlx_s197')):
    P = {k: np.zeros((len(v2), L, 2), np.float32) for k in ('pooled', 'regime', 'regime_w')}
    mods = [model(n) for n in pair]
    print('model pooled large-tick t0 bin values:', np.round((mods[1].m1[0] / mods[1].m0[0].clamp_min(1e-9)).cpu().numpy(), 3).tolist(), flush=True)
    with torch.no_grad():
        for i in range(0, len(v2), 16):
            ids = v2[i:i + 16]; gs = rv[i:i + 16]
            x = torch.from_numpy(np.asarray(VX[ids])).cuda().float()
            for which, mdl in ((0, mods[0]), (1, mods[1])):
                st = None; outs = []
                for t in range(0, L, 5000):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        o, st = mdl(x[:, t:t + 5000], st)
                    outs.append(o.float())
                o = torch.cat(outs, 1); pr = o[..., 2:].view(*o.shape[:2], 2, NB).softmax(-1)
                sel = (gs == 3) if which == 1 else (gs != 3)
                if not sel.any(): continue
                P['pooled'][i:i + 16][sel] = o[..., :2].cpu().numpy()[sel]
                for key, wtd in (('regime', 0), ('regime_w', 1)):
                    m1 = torch.tensor(np.stack([TAB[(wtd, g)][0] for g in gs]), dtype=torch.float32).cuda()[:, None]; m0 = torch.tensor(np.stack([TAB[(wtd, g)][1] for g in gs]), dtype=torch.float32).cuda()[:, None]
                    p = (pr * m1).sum(-1) / ((pr * m0).sum(-1) + 1e-4)
                    P[key][i:i + 16][sel] = p.cpu().numpy()[sel]
    for k, p in P.items():
        r = [score(y[rv == g], p[rv == g], ms[rv == g])[0] for g in range(4)]
        print(f'{pair[0]}+{pair[1]} {k:9s} V2 all {score(y, p, ms)[0]:.5f} | r0 {r[0]:.4f} r1 {r[1]:.4f} r2 {r[2]:.4f} r3 {r[3]:.4f}', flush=True)
