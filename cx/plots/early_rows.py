"""V2 score restricted to rows 99-1000 / 1000-3000 / later, per large tick vs small ticks, for cached members. python plots/early_rows.py M1+M2 M3+M4 ..."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
specs = sys.argv[1:]; sys.argv = sys.argv[:1]
exec(open('/workspace/cx/plots/v2abs.py').read().split('G = [v2]')[0])
def wpr(ids, P, lo, hi):
    ys, ps, ws = [], [], []
    for i in ids:
        m = VM[i] * ((np.arange(L) >= lo) & (np.arange(L) < hi)); k = m > 0; ys.append(np.asarray(VY[i], np.float32)[k]); ps.append(P[i][k]); ws.append(m[k])
    y, p, w = map(np.concatenate, (ys, ps, ws)); o = []
    for t in range(2):
        yy = np.clip(y[:, t], -2, 2); pp = np.clip(p[:, t], -2, 2); ww = np.abs(yy) * w; s = ww.sum(); my, mp = (ww * yy).sum() / s, (ww * pp).sum() / s
        o.append((ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum()))
    return np.mean(o)
for spec in specs:
    P = sum(np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in spec.split('+')) / len(spec.split('+')); out = []
    for g, name in [(3, 'large'), (0, 'r0')]:
        ids = v2[reg[v2] == g]; out.append(name + ' ' + ' '.join(f'{wpr(ids, P, lo, hi):.4f}' for lo, hi in [(99, 1000), (1000, 3000), (3000, 20000)]))
    print(f'{spec[:40]:40s} rows[99-1k, 1-3k, 3k+]: ' + ' | '.join(out), flush=True)
