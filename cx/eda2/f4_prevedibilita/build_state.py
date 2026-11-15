"""Compact interpretable causal state per row, identical for train (subset, rows weighted by P(scored)=train_pm) and valid (scored rows).
Columns: reg, spread_hat, lastdir (sign of decoded mid change at last i0 quote change), lastsp (sign of last spread change),
mom10 (decoded mid displacement over the last 10 quote changes, ticks), age (rows since last quote change), bb, ba (decoded best queues,
standardized as in common.Unmix), bbdep, badep (queue change since last quote change), ntr (i0 trade rows since last quote change),
ev200 (quote changes in last 200 rows), i1act (i1 changed rows in last 50), y0, y1 (units of tick), w (mask weight), seq, row."""
import sys, os, numpy as np, torch
from multiprocessing import Pool
sys.path.insert(0, '/workspace/cx'); from common import D, L, Unmix
torch.set_num_threads(1)
SPW = np.load('spread_w.npy'); DW = np.load('dir_w.npy')   # (4,23) ; (4,2,23) [dspread, dmid]
um = None
def wsum(v, n):
    c = np.cumsum(v, 0, dtype=np.float64); c2 = np.zeros_like(c); c2[n:] = c[:-n]; return (c - c2).astype(np.float32)
def build(args):
    split, i = args
    global um
    if um is None: um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
    X = np.load(D + f'{split}_x.npy', mmap_mode='r'); Y = np.load(D + f'{split}_y.npy', mmap_mode='r'); U = np.load(D + f'{split}_unit.npy')
    g = int(np.argmin(np.abs(U[i] - np.array([.125, .241, .469, .657]))))
    x = np.asarray(X[i], np.float32); y = np.asarray(Y[i], np.float32) / U[i]
    if split == 'valid':
        w = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[i]).astype(np.float32)
    else:
        w = np.asarray(np.load(D + 'train_pm.npy', mmap_mode='r')[i]).astype(np.float32); w[w < .05] = 0
    w[:99] = 0
    with torch.no_grad(): u = um(torch.from_numpy(x[None]), torch.from_numpy(x[None, 0])).numpy()[0]
    bb, ba = u[:, 4], u[:, 54]
    ev = x[:, 110] < -5; ev[0] = False
    idx = np.arange(L); last = np.maximum.accumulate(np.where(ev, idx, 0))
    dx = np.diff(x[:, :22], axis=0, prepend=x[:1, :22])
    dmid = np.where(ev, np.c_[dx, np.ones(L)] @ DW[g, 1], 0).astype(np.float32)
    dspr = np.where(ev, np.c_[dx, np.ones(L)] @ DW[g, 0], 0).astype(np.float32)
    spread = np.clip(np.round(np.c_[x[:, :22], np.ones(L)] @ SPW[g]), 1, 12).astype(np.float32)
    lastdir = np.sign(np.round(dmid[last] * 2)).astype(np.float32)          # half-tick resolution
    lastsp = np.sign(np.round(dspr[last])).astype(np.float32)
    ce = np.cumsum(ev); cm = np.cumsum(dmid)
    evpos = np.flatnonzero(ev); k = ce - 10
    ref = np.where(k > 0, cm[evpos[np.clip(k - 1, 0, max(len(evpos) - 1, 0))]] if len(evpos) else 0, 0)
    mom10 = (cm - ref).astype(np.float32)
    age = (idx - last).astype(np.float32)
    trd = (np.diff(x[:, 44:48], axis=0, prepend=x[:1, 44:48]) != 0).any(1)
    ctr = np.cumsum(trd); ntr = (ctr - ctr[last]).astype(np.float32)
    i1c = (np.diff(x[:, 52:104], axis=0, prepend=x[:1, 52:104]) != 0).any(1)
    S = np.c_[np.full(L, g), spread, lastdir, lastsp, mom10, age, bb, ba, bb - bb[last], ba - ba[last], ntr, wsum(ev, 200), wsum(i1c, 50), y, w, np.full(L, i), idx].astype(np.float32)
    return S[w > 0]
NAMES = ['reg', 'spread', 'lastdir', 'lastsp', 'mom10', 'age', 'bb', 'ba', 'bbdep', 'badep', 'ntr', 'ev200', 'i1act', 'y0', 'y1', 'w', 'seq', 'row']
if __name__ == '__main__':
    split = sys.argv[1]
    if split == 'valid': ids = list(range(1873))
    else: ids = list(np.random.RandomState(0).permutation(10607)[:int(sys.argv[2])])
    with Pool(24) as pool: res = pool.map(build, [(split, i) for i in ids], chunksize=4)
    S = np.concatenate(res); np.save(f'state_{split}.npy', S); print(split, S.shape, flush=True)
