"""Per-sequence online HEAD adaptation (richer than the closed scale recalibration): at each block start b (every 1000 rows), fit a ridge
correction y - p ~ F beta on the sequence's own past rows [99, b - delay) (labels reconstructable after the horizon), F = the 32 model outputs
(2 readouts + 30 bin logits, standardised per sequence-past), weights |y| * q (q = predicted scored-mask prob; the true mask is unknown at test);
apply to rows [b, b+1000). Judge: pooled weighted Pearson on ALL valid. python plots/seq_head_adapt.py MODEL"""
import numpy as np, sys, torch, os
sys.path.insert(0, '/workspace/cx'); from common import *
exec(open('/workspace/cx/plots/v2abs.py').read().split('G = [v2]')[0].split('"""', 2)[2])
name = sys.argv[1]; VX, _ = load('valid'); ids = np.arange(len(U)); Q = np.load(D + 'valid_pm_fromv2.npy', mmap_mode='r')
cache = f'/dev/shm/sha_{name}.npy'
if not os.path.exists(cache):
    ck = torch.load(f'runs/{name}.pt', weights_only=False); m = Net(ck['dscale'], **ck['cfg']).cuda().eval(); m.load_state_dict(ck['sd'])
    O = np.lib.format.open_memmap(cache, 'w+', np.float16, (len(ids), L, 32))
    for i in range(0, len(ids), 32):
        x = torch.from_numpy(np.asarray(VX[ids[i:i + 32]])).cuda().float(); st = None; ps = []
        with torch.no_grad():
            for t in range(0, L, 5000):
                o, st = m(x[:, t:t + 5000], st); ps.append(o.float())
        O[i:i + 32] = torch.cat(ps, 1).cpu().numpy()
    O.flush(); del O
O = np.load(cache, mmap_mode='r')
P0 = {i: np.asarray(O[i][:, :2], np.float32) for i in ids}
print(f'{name} base ALLV {wp(ids, P0):.4f}', flush=True)
def run(delay, lam, wmode, feats):
    P = {}
    for i in ids:
        o = np.asarray(O[i], np.float32); y = np.clip(np.asarray(VY[i], np.float32), -2, 2); p = o[:, :2].copy()
        F = o[:, :2] if feats == 'p' else o
        q = np.asarray(Q[i], np.float32) if wmode == 'q' else np.ones(L, np.float32)
        for b in range(1100, L, 1000):
            e = b - delay
            if e < 600: continue
            Ft = F[99:e]; mu = Ft.mean(0); sd = Ft.std(0) + 1e-6; Z = (Ft - mu) / sd; Za = (F[b:b + 1000] - mu) / sd
            for t in range(2):
                w = np.abs(y[99:e, t]) * q[99:e]; r = y[99:e, t] - o[99:e, t]
                A = (Z * w[:, None]).T @ Z; g = (Z * w[:, None]).T @ r
                if not np.trace(A) > 0: continue
                beta = np.linalg.solve(A + (lam * np.trace(A) / A.shape[0] + 1e-6) * np.eye(A.shape[0]), g)
                p[b:b + 1000, t] = o[b:b + 1000, t] + Za @ beta
        P[i] = p
    s = [wp(ids, P)] + [wp(ids[reg == k], P) for k in range(4)]
    print(f'delay {delay} lam {lam} w {wmode} F {feats}: ALLV {s[0]:.4f} | r0 {s[1]:.4f} r1 {s[2]:.4f} r2 {s[3]:.4f} r3 {s[4]:.4f}', flush=True)
for delay, lam, wmode, feats in [(200, 10, 'q', 'p'), (200, 10, 'q', 'all'), (200, 100, 'q', 'all'), (200, 1, 'q', 'all'), (200, 10, '1', 'all'), (1000, 10, 'q', 'all')]:
    run(delay, lam, wmode, feats)
