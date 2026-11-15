"""Large-tick (unit .657) hidden-information probe, step 1: causal per-row engineered features on SCORED rows (>=99) of all valid
large-tick sequences + label classes (run/touch, direction, k) + cached train-only model predictions (avg q_LE8T s300..s600).
No feature uses labels or future rows. Output: scratchpad npz (path argv[1])."""
import sys, numpy as np, torch
from multiprocessing import Pool
from scipy.signal import lfilter
sys.path.insert(0, '/workspace/cx'); from common import D, L, Unmix
torch.set_num_threads(1)
OUT = sys.argv[1]
U = np.load(D + 'valid_unit.npy'); IDS = np.flatnonzero(np.abs(U - .657) < .01)

def ema(v, tau):      # causal row-time EMA along axis 0
    a = 1.0 / tau; return lfilter([a], [1, -(1 - a)], v, axis=0).astype(np.float32)

def wsum(v, n):       # causal trailing window sum (rows t-n+1..t)
    c = np.cumsum(v, 0, dtype=np.float64); c2 = np.zeros_like(c); c2[n:] = c[:-n]; return (c - c2).astype(np.float32)

def since_last(ev):   # rows since last True (large if never)
    idx = np.arange(len(ev)); last = np.maximum.accumulate(np.where(ev, idx, -10 ** 6)); return (idx - last).astype(np.float32), last

def ffill_at(v, last):  # value of v at row 'last' (the last event row), v (L,k)
    out = v[np.clip(last, 0, None)]; out[last < 0] = np.nan; return out

um = None
def feats(i):
    global um
    if um is None: um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
    X = np.load(D + 'valid_x.npy', mmap_mode='r'); Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r')
    x = np.asarray(X[i], np.float32); m = np.asarray(M[i]).copy(); m[:99] = False
    with torch.no_grad(): u = um(torch.from_numpy(x[None]), torch.from_numpy(x[None, 0])).numpy()[0]
    s0, ds0 = u[:, 0:11], u[:, 11:22]        # i0 bid volume comps (4 best, 7 L2, 9 L3), ds
    s1, ds1 = u[:, 44:55], u[:, 55:66]       # i0 ask volume comps (10 best)
    s2, s3 = u[:, 88:99], u[:, 132:143]      # i1 bid / ask comps
    d = np.diff(x, axis=0, prepend=x[:1])
    ev = x[:, 110] < -5                       # i0 quote change (a6 sentinel)
    ev1 = x[:, 111] < -5                      # i1 event sentinel (a7)
    trd0 = (d[:, 44:48] != 0).any(1); trd1 = (d[:, 48:52] != 0).any(1)          # i0 trade groups
    i1c = (d[:, 52:104] != 0).any(1); i0v = (d[:, 22:44] != 0).any(1); i0p = (d[:, 0:22] != 0).any(1)
    rs_ev, last = since_last(ev); rs_t0, _ = since_last(trd0); rs_t1, _ = since_last(trd1); rs_i1, _ = since_last(i1c)
    bb, ba = s0[:, 4], s1[:, 10]; b2, b3 = s0[:, 7], s0[:, 9]
    dbb, dba = ds0[:, 4], ds1[:, 10]
    # queue depletion since last quote change (decoded best queues and all i0 comps)
    S = np.c_[s0, s1]
    at_ev = ffill_at(S, last); dep = S - at_ev
    # running min/max of best queues since last event
    seg = np.cumsum(ev)
    def segcum(v, fn):
        out = np.empty_like(v)
        for a_, b_ in zip(np.r_[0, np.flatnonzero(ev)], np.r_[np.flatnonzero(ev), L]):
            if b_ > a_: out[a_:b_] = fn(v[a_:b_])
        return out
    bmin = segcum(bb, np.minimum.accumulate); amin = segcum(ba, np.minimum.accumulate)
    bmax = segcum(bb, np.maximum.accumulate); amax = segcum(ba, np.maximum.accumulate)
    # last quote-change jump signature: price-col diff on the last event row (direction & size of the previous move)
    dpev = ffill_at(d[:, 0:22], last)
    dvev = ffill_at(d[:, 22:44], last)
    # trade sizes / aggression: |dtrade| per column, EMAs, size at last trade
    adt = np.abs(d[:, 44:52])
    lt0 = ffill_at(x[:, 44:52], since_last(trd0 | trd1)[1])
    a0 = x[:, 104]
    F = [x,                                                   # 112 raw
         s0, s1, s2, s3, ds0, ds1,                            # 66 decoded
         np.c_[bb - ba, (bb - ba) / (np.abs(bb) + np.abs(ba) + 1), b2 - ba, b3 - ba, bb + b2 - ba, bb - b2],
         ema(np.c_[dbb, dba, ds0[:, 7], ds0[:, 9]], 4), ema(np.c_[dbb, dba, ds0[:, 7], ds0[:, 9]], 16), ema(np.c_[dbb, dba, ds0[:, 7], ds0[:, 9]], 64),
         ema(np.abs(np.c_[ds0, ds1]), 16), ema(np.abs(np.c_[ds0, ds1]), 128),
         dep, np.c_[bmin, amin, bmax, amax, bb - bmax, ba - amax],
         dpev, dvev,
         ema(adt, 8), ema(adt, 64), lt0,
         np.c_[rs_ev, np.log1p(rs_ev), rs_t0, rs_t1, rs_i1, wsum(ev, 50), wsum(ev, 200), wsum(ev, 1000), wsum(ev, 5000),
               wsum(trd0, 20), wsum(trd0, 100), wsum(trd1, 20), wsum(trd1, 100), wsum(i1c, 20), wsum(i1c, 200), wsum(ev1, 200),
               wsum(i0v, 20), wsum(i0v, 200), wsum(i0p, 20), wsum(i0p, 200),
               ema(a0, 8), ema(a0, 64), ema(a0, 512), ema(np.exp(np.clip(a0, -20, 20)), 64),
               segcum(np.exp(np.clip(a0, -20, 20)), np.cumsum), segcum(trd0.astype(np.float32), np.cumsum), segcum(trd1.astype(np.float32), np.cumsum),
               segcum(i0v.astype(np.float32), np.cumsum), segcum(i1c.astype(np.float32), np.cumsum),
               np.arange(L, dtype=np.float32), seg.astype(np.float32)]]
    F = np.concatenate([f.reshape(L, -1) for f in F], 1)[m].astype(np.float32)
    y = np.asarray(Y[i], np.float32)[m]
    return i, F, y, np.flatnonzero(m)

if __name__ == '__main__':
    P = None
    for s in (300, 400, 500, 600):
        q = np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'][IDS].astype(np.float32); P = q if P is None else P + q
    P /= 4
    with Pool(12) as pool: res = pool.map(feats, list(IDS), chunksize=4)
    pos = {s: k for k, s in enumerate(IDS)}
    F = np.concatenate([r[1] for r in res]); Yv = np.concatenate([r[2] for r in res]); seq = np.concatenate([np.full(len(r[3]), r[0]) for r in res])
    row = np.concatenate([r[3] for r in res]); Pm = np.concatenate([P[pos[r[0]]][r[3]] for r in res])
    print('rows', F.shape, 'nan frac', np.isnan(F).mean())
    np.savez(OUT, F=F, y=Yv, seq=seq, row=row, p=Pm)
