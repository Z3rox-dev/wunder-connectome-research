"""Scout diagnostic (read-only): does the ABSOLUTE price path (reconstructed by integrating decoded i0 quote changes)
carry direction information beyond the 8-model base (forensic_base) on large-tick scored rows, esp. long waits?
Features: range position, mean-reversion oscillators, level-keyed empirical direction (support/resistance memory),
plus i1 cumulative drift since last i0 change (cross-instrument lagged adjustment).
Output: per-feature weighted AUC on next-direction label, and sequence-split residual fits on the real metric."""
import sys, numpy as np
from multiprocessing import Pool
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/cx/eda2/f5_regola')
from path import path, reg, U
B = np.load('/workspace/cx/plots/forensic_base.npy', mmap_mode='r')
M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r')
L = 20000

def ema(v, tau):
    from scipy.signal import lfilter
    a = 1.0 / tau; z = lfilter([a], [1, -(1 - a)], v - v[0]) + v[0]; return z

def roll_minmax(v, w):
    import pandas as pd
    s = pd.Series(v); return s.rolling(w, min_periods=1).min().values, s.rolling(w, min_periods=1).max().values

def feats(s):
    x, y, sp, ev, bid, ask = path(s)
    ev[0] = False
    p = np.asarray(B[s], np.float32)
    m = np.asarray(M[s]).copy(); m[:99] = False
    idx = np.arange(L)
    last = np.maximum.accumulate(np.where(ev, idx, 0)); age = idx - last
    nxt = np.minimum.accumulate(np.where(ev, idx, 10**9)[::-1])[::-1]; nxt2 = np.r_[nxt[1:], 10**9]
    tonext = np.where(nxt2 < 10**9, nxt2 - idx, 99999)
    m2 = (bid + ask).astype(np.float64)
    F = {}
    for w in (2000, 10000):
        lo, hi = roll_minmax(m2, w); F[f'rpos{w}'] = np.where(hi > lo, (m2 - lo) / np.maximum(hi - lo, 1) - .5, 0)
    lo, hi = np.minimum.accumulate(m2), np.maximum.accumulate(m2); F['rposAll'] = np.where(hi > lo, (m2 - lo) / np.maximum(hi - lo, 1) - .5, 0)
    for tau in (300, 3000):
        F[f'osc{tau}'] = m2 - ema(m2, tau)
    # level-keyed memory: at each completed event, record direction keyed by the PRE-event bid level (spread-1 state)
    e = np.flatnonzero(ev)
    up_c, dn_c, t_last = {}, {}, {}
    lvl_up = np.zeros(L); lvl_dn = np.zeros(L); lvl_age = np.full(L, 20000.)
    lvl_upd = np.zeros(L); lvl_dnd = np.zeros(L)  # decayed (half-life ~ 2000 rows)
    upd, dnd = {}, {}
    ptr = 0; cur_b = None
    # iterate rows in segments between events (state constant within segment for keyed lookups)
    seg_starts = np.r_[0, e]; seg_ends = np.r_[e, L]
    for a_, b_ in zip(seg_starts, seg_ends):
        if a_ > 0:  # event at a_: record direction from previous level
            pb = bid[a_ - 1]; dmid = m2[a_] - m2[a_ - 1]
            if dmid > 0: up_c[pb] = up_c.get(pb, 0) + 1
            if dmid < 0: dn_c[pb] = dn_c.get(pb, 0) + 1
            # decayed counts
            for dct, dirn in ((upd, dmid > 0), (dnd, dmid < 0)):
                v, t0 = dct.get(pb, (0., a_)); v = v * 0.5 ** ((a_ - t0) / 2000.) + (1. if dirn else 0.); dct[pb] = (v, a_)
            t_last[pb] = a_
        if b_ <= a_: continue
        cb = bid[a_]
        lvl_up[a_:b_] = up_c.get(cb, 0); lvl_dn[a_:b_] = dn_c.get(cb, 0)
        if cb in t_last: lvl_age[a_:b_] = np.arange(a_, b_) - t_last[cb]
        for dct, out in ((upd, lvl_upd), (dnd, lvl_dnd)):
            if cb in dct:
                v, t0 = dct[cb]; out[a_:b_] = v * 0.5 ** ((np.arange(a_, b_) - t0) / 2000.)
    F['lvl_dir'] = (lvl_up - lvl_dn) / (lvl_up + lvl_dn + 2)
    F['lvl_n'] = np.log1p(lvl_up + lvl_dn)
    F['lvl_dird'] = (lvl_upd - lvl_dnd) / (lvl_upd + lvl_dnd + 1)
    F['lvl_age'] = np.log1p(lvl_age)
    # bounce memory at the neighbouring levels: has price been ABOVE the current ask before (resistance broken) etc.
    F['vis_above'] = np.log1p(np.maximum(0, np.maximum.accumulate(m2) - m2))
    F['vis_below'] = np.log1p(np.maximum(0, m2 - np.minimum.accumulate(m2)))
    # cross-instrument: i1 majority-sign price drift, cumulated, measured since last i0 event and over windows
    dx1 = np.diff(x[:, 52:74], axis=0, prepend=x[:1, 52:74]); d1 = np.sign(np.sign(dx1).sum(1))
    DW = np.load("/workspace/cx/eda2/f4_prevedibilita/dir_w.npy"); e1 = np.abs(dx1).sum(1) > 1e-3; dlin = np.zeros(L); dlin[e1] = np.c_[dx1[e1], np.ones(e1.sum())] @ DW[3, 1]
    cl = np.cumsum(dlin); F["i1L_since"] = cl - cl[last]; F["i1L_w200"] = cl - cl[np.maximum(idx - 200, 0)]; F["i1L_w2000"] = cl - cl[np.maximum(idx - 2000, 0)]
    c1 = np.cumsum(d1)
    F['i1_since'] = c1 - c1[last]
    for w in (200, 2000):
        F[f'i1_w{w}'] = c1 - c1[np.maximum(idx - w, 0)]
        F[f'i0_w{w}'] = m2 - m2[np.maximum(idx - w, 0)]
    r = np.flatnonzero(m)
    u = U[s]
    out = dict(seq=np.full(len(r), s), y0=y[r, 0], y1=y[r, 1], p0=p[r, 0], p1=p[r, 1], age=age[r], tonext=tonext[r], sp=sp[r])
    for k, v in F.items(): out[k] = np.asarray(v, np.float64)[r]
    # sequence-level i0~i1 co-movement at several window lengths (non-overlapping blocks)
    cm = {}
    for w in (20, 200, 2000):
        nb = L // w; a0 = m2[np.arange(nb) * w + w - 1] - m2[np.arange(nb) * w]; a1 = c1[np.arange(nb) * w + w - 1] - c1[np.arange(nb) * w]
        cm[w] = np.corrcoef(a0, a1)[0, 1] if a0.std() > 0 and a1.std() > 0 else np.nan
    return out, cm

if __name__ == '__main__':
    seqs = np.flatnonzero(reg == 3)
    with Pool(24) as pool: res = pool.map(feats, seqs, chunksize=4)
    keys = res[0][0].keys()
    T = {k: np.concatenate([o[0][k] for o in res]) for k in keys}
    np.savez('/workspace/cx/scratch_lit/sr_rows.npz', **T)
    CM = {w: np.array([o[1][w] for o in res]) for w in (20, 200, 2000)}
    for w, v in CM.items(): print(f'i0~i1 block co-movement corr, block {w} rows: mean {np.nanmean(v):+.4f} sd {np.nanstd(v):.4f} median {np.nanmedian(v):+.4f}')
    print('rows', len(T['seq']))
