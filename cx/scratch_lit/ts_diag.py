"""Long-memory order-sign test: signed trade proxy (which best queue shrank at a non-event trade row), EMAs in TRADE time
(half-lives 30/300/3000 trades), against the base model on large-tick scored rows (4 sequence folds)."""
import sys, numpy as np, torch
from multiprocessing import Pool
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/eda2/f5_regola')
from common import Unmix
from path import path, reg
torch.set_num_threads(1)
B = np.load('/workspace/cx/plots/forensic_base.npy', mmap_mode='r'); M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r'); L = 20000
um = None
def one(s):
    global um
    if um is None: um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
    x, y, sp, ev, bid, ask = path(s); ev[0] = False
    with torch.no_grad(): u = um(torch.from_numpy(x[None]), torch.from_numpy(x[None, 0])).numpy()[0]
    qb, qa = -u[:, 4], -u[:, 54]
    dqb = np.diff(qb, prepend=qb[0]); dqa = np.diff(qa, prepend=qa[0])
    trd = np.r_[False, (np.abs(np.diff(x[:, 48:52], axis=0)).sum(1) > 1e-4)] | (x[:, 109] < -5)
    tr = trd & ~ev
    sg = np.where(tr, np.sign(dqb - dqa) * ((np.abs(dqb) > 1e-3) | (np.abs(dqa) > 1e-3)), 0.)
    idx = np.arange(L); last = np.maximum.accumulate(np.where(ev, idx, 0))
    cs = np.cumsum(sg); F = {'ts_since': cs - cs[last]}
    for hl in (30, 300, 3000):
        a = 1 - 0.5 ** (1 / hl); e = np.zeros(L); v = 0.
        for t in np.flatnonzero(tr): pass
        # trade-time EMA via loop over trade rows only
        tt = np.flatnonzero(sg != 0); vals = np.zeros(len(tt)); v = 0.
        for j, t in enumerate(tt): v = (1 - a) * v + a * sg[t]; vals[j] = v
        k = np.searchsorted(tt, idx, 'right') - 1; F[f'ts_ema{hl}'] = np.where(k >= 0, vals[np.maximum(k, 0)], 0.)
    m = np.asarray(M[s]).copy(); m[:99] = False; r = np.flatnonzero(m); p = np.asarray(B[s], np.float32)
    age = idx - last
    out = dict(seq=np.full(len(r), s), y0=y[r, 0], y1=y[r, 1], p0=p[r, 0], p1=p[r, 1], age=age[r])
    for kk, v in F.items(): out[kk] = v[r]
    # sanity: does proxy sign at the last trade before an event agree with the event direction?
    e = np.flatnonzero(ev); m2 = bid + ask; ok = []
    for t in e:
        if t > 0 and sg[t - 1] != 0 and m2[t] != m2[t - 1]: ok.append(np.sign(m2[t] - m2[t - 1]) == sg[t - 1])
    return out, (np.mean(ok) if ok else np.nan, len(ok), tr.mean())
if __name__ == '__main__':
    seqs = np.flatnonzero(reg == 3)
    with Pool(24) as pool: res = pool.map(one, seqs, chunksize=4)
    T = {k: np.concatenate([o[0][k] for o in res]) for k in res[0][0]}
    np.savez('/workspace/cx/scratch_lit/ts_rows.npz', **T)
    a = np.array([o[1] for o in res]); print('proxy sign at trade row just before an event agrees with event direction: %.3f (n %d), trade-row share %.3f' % (np.nanmean(a[:, 0]), a[:, 1].sum(), a[:, 2].mean()))
