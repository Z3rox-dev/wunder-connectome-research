"""honest V2 scores of several models / groups under alternative scoring masks, and deltas against the first.
usage: mk2.py GROUP [GROUP...]   GROUP = label=NAME+NAME (mean of the predictions)
masks: true is_scored | causal mask probability pm | pm^.5 | every row | true mask far from the next quote change (>20 rows) | near"""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx')
from fbm import *
groups = [(g.split('=')[0], g.split('=')[1].split('+')) for g in sys.argv[1:]]
names = list(dict.fromkeys(n for _, ns in groups for n in ns)); ix = {n: i for i, n in enumerate(names)}; K = len(names)
Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); PM = np.load(D + 'valid_pm_fromv2.npy', mmap_mode='r')
Ps = [np.load(PRED + n + '.npy', mmap_mode='r') for n in names]; X = np.load(D + 'valid_x.npy', mmap_mode='r')
kinds = ['true', 'pm', 'pm^.5', 'all', 'true_far', 'true_near', 'pm_far', 'pm_near']
G = len(groups); A = np.zeros((len(kinds), G, 4, 2, 6)); pos = np.arange(L)
for s in V2:
    r = RV[s]; y = np.clip(np.asarray(Y[s]).astype(np.float64), -2, 2); m = np.asarray(M[s]).astype(bool).copy(); m[:WARM] = False
    pm = np.asarray(PM[s]).astype(np.float64); pm[:WARM] = 0; ok = (pos >= WARM) * 1.0
    P = [np.clip(np.asarray(p[s]).astype(np.float64), -2, 2) for p in Ps]
    ev = np.asarray(X[s])[:, 110].astype(np.float32) < -5
    nxt = np.where(ev, pos, 10**8); nxt = np.minimum.accumulate(nxt[::-1])[::-1]; nxt = np.concatenate([nxt[1:], [10**8]]); near = (nxt - pos) <= 20
    ws = [m * 1.0, pm, np.sqrt(pm), ok, (m & ~near) * 1.0, (m & near) * 1.0, pm * (~near), pm * near]
    for gi, (_, ns) in enumerate(groups):
        p = np.mean([P[ix[n]] for n in ns], 0)
        for ki, w0 in enumerate(ws):
            for k in (0, 1):
                w = w0 * np.abs(y[:, k]); A[ki, gi, r, k] += [w.sum(), (w * y[:, k]).sum(), (w * p[:, k]).sum(), (w * y[:, k] ** 2).sum(), (w * p[:, k] ** 2).sum(), (w * y[:, k] * p[:, k]).sum()]
def wp(a):
    out = []
    for k in (0, 1):
        s, sy, sp_, syy, spp, syp = a[k]
        cov = syp / s - sy * sp_ / s ** 2; vy = syy / s - (sy / s) ** 2; vp = spp / s - (sp_ / s) ** 2; out.append(cov / np.sqrt(max(vy * vp, 1e-30)))
    return float(np.mean(out))
np.save('/dev/shm/pred/_mk2_last.npy', A)
for ki, kn in enumerate(kinds):
    print(f'\n== mask {kn}:   ' + f"{'':16s}{'ALL':>8s}{'r0':>8s}{'r1':>8s}{'r2':>8s}{'r3':>8s}")
    base = None
    for gi, (lab, _) in enumerate(groups):
        v = [wp(A[ki, gi].sum(0))] + [wp(A[ki, gi, r]) for r in range(4)]
        if base is None: base = v; print(f'   {lab:26s}' + ''.join(f'{x:8.4f}' for x in v))
        else: print(f'   {lab:26s}' + ''.join(f'{x:8.4f}' for x in v) + '   delta ' + ' '.join(f'{(x - b) * 1e4:+6.1f}' for x, b in zip(v, base)))
