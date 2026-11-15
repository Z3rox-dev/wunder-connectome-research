"""WHERE ARE THE POINTS in a small-tick regime (default r0 = tick .125): weight share and local weighted correlation of an ensemble by row state
(rows since last i0 quote change, recent i0 quote-change activity, recent i1 trade activity, |y| size, position). python plots/smalltick_map.py REG M1+M2+..."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
g0 = int(sys.argv[1]); spec = sys.argv[2]; sys.argv = sys.argv[:1]
exec(open('/workspace/cx/plots/v2abs.py').read().split('G = [v2]')[0])
VX, _ = load('valid'); ns = spec.split('+'); P = sum(np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in ns) / len(ns)
ids = v2[reg[v2] == g0]; R = np.arange(L)
cols = dict(y=[], p=[], w=[], rs=[], act=[], i1=[], pos=[])
for i in ids:
    x = np.asarray(VX[i], np.float32); m = VM[i] * (R >= 99); k = m > 0
    ev = x[:, 110] < -5; last = np.maximum.accumulate(np.where(ev, R, 0)); rs = R - last
    ce = np.cumsum(ev); act = ce - np.concatenate([np.zeros(200), ce[:-200]])
    d1 = np.concatenate([[0], (np.abs(np.diff(x[:, 96:104], axis=0)).sum(1) > 0).astype(np.float32)]); c1 = np.cumsum(d1); i1 = c1 - np.concatenate([np.zeros(50), c1[:-50]])
    cols['y'].append(np.clip(np.asarray(VY[i], np.float32)[k], -2, 2)); cols['p'].append(np.clip(P[i][k], -2, 2)); cols['w'].append(m[k])
    cols['rs'].append(rs[k]); cols['act'].append(act[k]); cols['i1'].append(i1[k]); cols['pos'].append(R[k])
c = {k: np.concatenate(v) for k, v in cols.items()}
def wpc(sel):
    o = []
    for t in range(2):
        y, p = c['y'][sel, t], c['p'][sel, t]; ww = np.abs(y) * c['w'][sel]; s = ww.sum(); my, mp = (ww * y).sum() / s, (ww * p).sum() / s
        o.append((ww * (y - my) * (p - mp)).sum() / np.sqrt((ww * (y - my) ** 2).sum() * (ww * (p - mp) ** 2).sum()))
    return np.mean(o), (np.abs(c['y'][sel]) * c['w'][sel][:, None]).sum()
tot = (np.abs(c['y']) * c['w'][:, None]).sum(); print(f'regime {g0}: {len(ids)} V2 seqs, all rows corr {wpc(np.ones(len(c["w"]), bool))[0]:.4f}')
def show(name, v, edges):
    print(f'-- {name}')
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (v >= lo) & (v < hi)
        if sel.sum() < 1000: continue
        r, wt = wpc(sel); print(f'   [{lo:>6g}, {hi:>6g})  weight share {wt / tot:5.1%}  corr {r:.4f}')
show('rows since last i0 quote change', c['rs'], [0, 1, 2, 4, 8, 16, 32, 64, 128, 1e9])
show('i0 quote changes in last 200 rows', c['act'], [0, 5, 10, 20, 40, 80, 1e9])
show('rows with i1 trades in last 50 rows', c['i1'], [0, 1, 3, 6, 12, 25, 51])
show('row position', c['pos'], [99, 1000, 3000, 6000, 10000, 15000, 20000])
ay = np.abs(c['y']).max(1); show('max |y| of the row (t0,t1)', ay, [0, 0.25, 0.5, 1, 1.5, 2.01])
