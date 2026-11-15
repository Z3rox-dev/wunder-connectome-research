"""Row-level (scored rows) and event-level tables for the quote-change study. Label-free path from f5_regola/path.py; queues from common.Unmix.
Row table: causal features + diagnostics (rows to next event, next transition) + model preds (forensic_base) + labels (ticks)."""
import sys, numpy as np, torch
from multiprocessing import Pool
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/eda2/f5_regola')
from common import D, L, Unmix, splits
from path import path, reg, U
torch.set_num_threads(1)
B = np.load('/workspace/cx/plots/forensic_base.npy', mmap_mode='r')
M = np.load(D + 'valid_m.npy', mmap_mode='r')
sp_ = splits(); HALF = np.zeros(1873, np.int8); HALF[sp_['v2']] = 1
um = None
def ema(v, tau):
    from scipy.signal import lfilter
    a = 1.0 / tau; return lfilter([a], [1, -(1 - a)], v, axis=0).astype(np.float32)
def since(evb):
    idx = np.arange(len(evb)); last = np.maximum.accumulate(np.where(evb, idx, -10**6)); return np.minimum(idx - last, 20000).astype(np.float32), last
RN = ['seq', 'row', 'reg', 'half', 'y0', 'y1', 'p0', 'p1', 'sp', 'age', 'tonext', 'nb', 'na', 'nsp', 'lb', 'la', 'qb', 'qa', 'qb_ev', 'qa_ev',
      'dqb16', 'dqa16', 'dqb64', 'dqa64', 'sqb', 'sqa', 'ntr', 'tr16', 'mom10', 'i1act', 'a0', 'a2', 'a3', 'a4', 'a5', 'a7', 'ev200', 'w']
def build(s):
    global um
    if um is None: um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
    x, y, sp, ev, bid, ask = path(s)
    with torch.no_grad(): u = um(torch.from_numpy(x[None]), torch.from_numpy(x[None, 0])).numpy()[0]
    qb, qa = -u[:, 4], -u[:, 54]
    ev[0] = False
    age, last = since(ev)
    idx = np.arange(L)
    nxt = np.minimum.accumulate(np.where(ev, idx, 10**9)[::-1])[::-1]       # next event row >= t (event at t counts as current)
    nxt2 = np.r_[nxt[1:], 10**9]                                             # next event strictly after t
    tonext = np.where(nxt2 < 10**9, nxt2 - idx, 99999).astype(np.float32)
    j = np.clip(nxt2, 0, L - 1)
    nb = np.where(nxt2 < 10**9, bid[j] - bid, 0); na = np.where(nxt2 < 10**9, ask[j] - ask, 0); nsp = np.where(nxt2 < 10**9, sp[j], sp)
    lp = np.clip(last, 0, None); lpm = np.clip(lp - 1, 0, None)
    lb = (bid[lp] - bid[lpm]) * (last > 0); la = (ask[lp] - ask[lpm]) * (last > 0)
    qb_ev = qb[lp]; qa_ev = qa[lp]
    dqb = np.diff(qb, prepend=qb[0]); dqa = np.diff(qa, prepend=qa[0])
    sqb, _ = since(np.abs(dqb) > 1e-4); sqa, _ = since(np.abs(dqa) > 1e-4)
    trd = np.r_[False, (np.abs(np.diff(x[:, 48:52], axis=0)).sum(1) > 1e-4)] | (x[:, 109] < -5)
    cs = np.cumsum(trd); ntr = (cs - cs[lp]).astype(np.float32)
    tr16 = np.convolve(trd.astype(np.float32), np.ones(16), 'full')[:L]
    m2 = bid + ask; evi = np.flatnonzero(ev); k = np.searchsorted(evi, idx, 'right')
    back = evi[np.clip(k - 10, 0, None)] if len(evi) else idx; mom10 = np.where(k >= 10, m2 - m2[np.clip(back - 1, 0, None)], 0).astype(np.float32) if len(evi) else np.zeros(L, np.float32)
    i1c = np.r_[0, (np.abs(np.diff(x[:, 52:74], axis=0)).sum(1) > 1e-4)].astype(np.float32); i1act = np.convolve(i1c, np.ones(50), 'full')[:L]
    ev200 = np.convolve(ev.astype(np.float32), np.ones(200), 'full')[:L]
    m = np.asarray(M[s]).copy(); m[:99] = False; r = np.flatnonzero(m)
    p = np.asarray(B[s], np.float32)
    cols = [np.full(L, s), idx, np.full(L, reg[s]), np.full(L, HALF[s]), y[:, 0], y[:, 1], p[:, 0], p[:, 1], sp, age, tonext, nb, na, nsp, lb, la, qb, qa, qb_ev, qa_ev,
            ema(dqb, 16) * 16, ema(dqa, 16) * 16, ema(dqb, 64) * 64, ema(dqa, 64) * 64, sqb, sqa, ntr, tr16, mom10, i1act,
            x[:, 104], x[:, 106], x[:, 107], x[:, 108 - 0] * 0 + x[:, 108], x[:, 109], x[:, 111], ev200, np.ones(L)]
    R = np.stack([np.asarray(c, np.float32)[r] for c in cols], 1)
    # fix: a4 is col 108, a5 col 109 (a0=104): recompute explicitly
    R[:, RN.index('a4')] = x[r, 108]; R[:, RN.index('a5')] = x[r, 109]
    # event table: per event, transition, spread before/after, label in interval, scored weight in interval
    E = []
    ee = evi[evi >= 99]
    for a_, b_ in zip(ee[:-1], ee[1:]):
        mm = m[a_:b_]; wsum = (np.abs(np.clip(y[a_:b_] * U[s], -2, 2)).sum(1) * mm).sum()
        E.append((s, reg[s], a_, b_ - a_, sp[a_ - 1], sp[a_], bid[a_] - bid[a_ - 1], ask[a_] - ask[a_ - 1], y[a_ - 1, 0], y[a_ - 1, 1], y[a_, 0], y[a_, 1], wsum, mm.sum()))
    return R, np.array(E, np.float32).reshape(-1, 14)
if __name__ == '__main__':
    with Pool(24) as pool: out = pool.map(build, range(1873), chunksize=4)
    R = np.concatenate([o[0] for o in out]); E = np.concatenate([o[1] for o in out])
    np.save('rows.npy', R); np.save('events.npy', E); print(R.shape, E.shape)
