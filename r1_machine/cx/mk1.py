"""score of honest models on validation under alternative scoring masks.  usage: mk1.py NAME[+NAME..] [split v1|v2]
masks: true is_scored; causal mask probability pm (weights |y|*pm on every row >= 99); all rows; pm tempered.
per regime and pooled.  pm = data/valid_pm_fromv2.npy (mask model fitted on V2 -> honest on V1)."""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx')
from fbm import *
names = sys.argv[1].split('+'); split = {'v1': V1, 'v2': V2}[sys.argv[2] if len(sys.argv) > 2 else 'v1']
Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); PMf = [f for f in ('valid_pm_fromv2.npy',) if os.path.exists(D + f)]
PM = np.load(D + PMf[0], mmap_mode='r'); Ps = [np.load(PRED + n + '.npy', mmap_mode='r') for n in names]; AG = age_all()
X = np.load(D + 'valid_x.npy', mmap_mode='r')
kinds = ['true', 'pm', 'pm^.5', 'pm^2', 'all', 'pm>.3', 'pm>.1', 'true&nearchg', 'true&far', 'pm_nearmatch']
# accumulators: [kind][regime][target] -> sums (w, wy, wp, wyy, wpp, wyp)
A = np.zeros((len(kinds), 4, 2, 6))
# selection by rows-to-next-quote-change
DB = [1, 2, 5, 10, 20, 50, 100, 300, 1000, 10**9]; SEL = np.zeros((4, len(DB), 3))   # count rows, sum true mask, sum pm
for s in split:
    r = RV[s]; y = np.clip(np.asarray(Y[s]).astype(np.float64), -2, 2); m = np.asarray(M[s]).astype(bool).copy(); m[:WARM] = False
    pm = np.asarray(PM[s]).astype(np.float64); pm[:WARM] = 0
    p = np.mean([np.clip(np.asarray(P[s]).astype(np.float64), -2, 2) for P in Ps], 0)
    ev = np.asarray(X[s])[:, 110].astype(np.float32) < -5; pos = np.arange(L)
    nxt = np.where(ev, pos, 10**8); nxt = np.minimum.accumulate(nxt[::-1])[::-1]; nxt = np.concatenate([nxt[1:], [10**8]])   # index of the next quote-change row strictly after t
    dist = np.clip(nxt - pos, 0, 10**8)
    ok = pos >= WARM
    b = np.digitize(dist, DB, right=True); b = np.minimum(b, len(DB) - 1)
    for j in range(len(DB)):
        q = ok & (b == j); SEL[r, j] += [q.sum(), m[q].sum(), pm[q].sum()]
    near = dist <= 20
    ws = [m.astype(float), pm, np.sqrt(pm), pm ** 2, ok.astype(float), (pm > .3) * ok * 1.0, (pm > .1) * ok * 1.0, (m & near) * 1.0, (m & ~near) * 1.0, None]
    for ki, w0 in enumerate(ws):
        if w0 is None: continue
        for k in (0, 1):
            w = w0 * np.abs(y[:, k]); A[ki, r, k] += [w.sum(), (w * y[:, k]).sum(), (w * p[:, k]).sum(), (w * y[:, k] ** 2).sum(), (w * p[:, k] ** 2).sum(), (w * y[:, k] * p[:, k]).sum()]
def wp(a):
    out = []
    for k in (0, 1):
        s, sy, sp_, syy, spp, syp = a[k]
        if s <= 0: return float('nan')
        cov = syp / s - sy * sp_ / s ** 2; vy = syy / s - (sy / s) ** 2; vp = spp / s - (sp_ / s) ** 2; out.append(cov / np.sqrt(max(vy * vp, 1e-30)))
    return float(np.mean(out))
print('model', '+'.join(names), 'split', sys.argv[2] if len(sys.argv) > 2 else 'v1', 'n seq', len(split))
print(f"{'mask':14s}{'ALL':>8s}{'r0':>8s}{'r1':>8s}{'r2':>8s}{'r3':>8s}   weight shares r0..r3")
for ki, kn in enumerate(kinds):
    if A[ki].sum() == 0: continue
    tot = A[ki].sum(0); sh = A[ki][:, :, 0].sum(1) / A[ki][:, :, 0].sum()
    print(f'{kn:14s}{wp(tot):8.4f}' + ''.join(f'{wp(A[ki, r]):8.4f}' for r in range(4)) + '   ' + ' '.join(f'{x:.3f}' for x in sh))
print('\nselection rate by rows to the next i0 quote change: true mask vs causal pm (ratio true/pm)')
print('regime  ' + ' '.join(f'{("<=" + str(d)) if d < 10**9 else "more":>9s}' for d in DB))
for r in range(4):
    print(f'r{r} true ' + ' '.join(f'{SEL[r, j, 1] / max(SEL[r, j, 0], 1):9.4f}' for j in range(len(DB))))
    print(f'r{r} pm   ' + ' '.join(f'{SEL[r, j, 2] / max(SEL[r, j, 0], 1):9.4f}' for j in range(len(DB))))
    print(f'r{r} share' + ' '.join(f'{SEL[r, j, 0] / SEL[r, :, 0].sum():9.4f}' for j in range(len(DB))))
