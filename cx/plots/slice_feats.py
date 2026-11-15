"""Slice discovery, step 1: ~90 interpretable causal row descriptors on SCORED rows (>=99) of ALL valid sequences, plus
baseline predictions (mean of 8 train-only LE8T members), member spread, y, regime, cluster, split.
No descriptor uses labels or future rows (spread s0hat = current-book decode from fresh_s0_stack2.py).
Output: scratchpad npz (argv[1])."""
import sys, os, numpy as np, torch
from multiprocessing import Pool
from scipy.signal import lfilter
sys.path.insert(0, '/workspace/cx'); from common import D, L, Unmix, splits
torch.set_num_threads(1)
OUT = sys.argv[1]
SP = '/tmp/claude-0/-workspace/80f324e4-964b-4f96-9c62-5dab9afffa50/scratchpad/'
STD = SP + 'slice_memstd.npy'
U = np.load(D + 'valid_unit.npy'); REG = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)

def ema(v, tau):
    a = 1.0 / tau; return lfilter([a], [1, -(1 - a)], v, axis=0).astype(np.float32)
def wsum(v, n):
    c = np.cumsum(v, 0, dtype=np.float64); c2 = np.zeros_like(c); c2[n:] = c[:-n]; return (c - c2).astype(np.float32)
def since_last(ev):
    idx = np.arange(len(ev)); last = np.maximum.accumulate(np.where(ev, idx, -10 ** 6)); return np.minimum(idx - last, 10 ** 5).astype(np.float32), last
def ffill_at(v, last):
    out = v[np.clip(last, 0, None)].astype(np.float32); out[last < 0] = np.nan; return out

NAMES = []
um = None
def feats(i):
    global um
    if um is None: um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
    X = np.load(D + 'valid_x.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r')
    B = np.load('/workspace/cx/plots/forensic_base.npy', mmap_mode='r'); S = np.load(STD, mmap_mode='r')
    S0 = np.load(SP + 's0hat_scored.npy', mmap_mode='r')
    x = np.asarray(X[i], np.float32); m = np.asarray(M[i]).copy(); m[:99] = False
    p = np.asarray(B[i], np.float32); ps = np.asarray(S[i], np.float32)
    with torch.no_grad(): u = um(torch.from_numpy(x[None]), torch.from_numpy(x[None, 0])).numpy()[0]
    s0, s1, s2, s3 = u[:, 0:11], u[:, 44:55], u[:, 88:99], u[:, 132:143]
    d = np.diff(x, axis=0, prepend=x[:1])
    ev = x[:, 110] < -5; ev1 = x[:, 111] < -5
    trd0 = (d[:, 44:48] != 0).any(1); trd1 = (d[:, 48:52] != 0).any(1)
    i1c = (d[:, 52:104] != 0).any(1); i0v = (d[:, 22:44] != 0).any(1); i1t = (d[:, 96:104] != 0).any(1)
    rs_ev, last = since_last(ev); rs_t0, _ = since_last(trd0); rs_t1, _ = since_last(trd1); rs_i1, _ = since_last(i1c); rs_ev1, _ = since_last(ev1)
    rs_i0v, _ = since_last(i0v)
    bb, ba = s0[:, 4], s1[:, 10]; b2, b3 = s0[:, 7], s0[:, 9]
    ib, ia = s2[:, 4], s3[:, 10]
    seg = np.cumsum(ev)
    at_ev = ffill_at(np.c_[bb, ba, p], last)
    # running max of best queues since last event
    def segcum(v, fn):
        out = np.empty_like(v)
        for a_, b_ in zip(np.r_[0, np.flatnonzero(ev)], np.r_[np.flatnonzero(ev), L]):
            if b_ > a_: out[a_:b_] = fn(v[a_:b_])
        return out
    bmax = segcum(bb, np.maximum.accumulate); amax = segcum(ba, np.maximum.accumulate)
    nev_seg_t = segcum(trd0.astype(np.float32) + trd1, np.cumsum); nev_seg_v = segcum(i0v.astype(np.float32), np.cumsum)
    # previous-segment length (duration of the last completed quiet period) and events per 1000 rows causal
    evi = np.flatnonzero(ev); prevlen = np.full(L, np.nan, np.float32)
    if len(evi) > 1:
        gaps = np.diff(evi).astype(np.float32); k = np.searchsorted(evi, np.arange(L), side='right') - 1   # index of last event
        ok = k >= 1; prevlen[ok] = gaps[k[ok] - 1]
    # prediction dynamics
    dp1 = p - np.r_[p[:1], p[:-1]]
    pe = ema(p, 64); pe8 = ema(p, 8)
    pabs_ema = ema(np.abs(p), 512)
    sp = np.full(L, np.nan, np.float32); sp[99:] = S0[i]
    a = x[:, 104:112]
    F = dict(
        p0=p[:, 0], p1=p[:, 1], ap0=np.abs(p[:, 0]), ap1=np.abs(p[:, 1]), psum=p[:, 0] + p[:, 1], pdiff=p[:, 0] - p[:, 1],
        std0=ps[:, 0], std1=ps[:, 1], rstd0=ps[:, 0] / (np.abs(p[:, 0]) + .05), rstd1=ps[:, 1] / (np.abs(p[:, 1]) + .05),
        dp1_0=dp1[:, 0], dp1_1=dp1[:, 1], adp1=np.abs(dp1).sum(1),
        pmEma64_0=p[:, 0] - pe[:, 0], pmEma64_1=p[:, 1] - pe[:, 1], pmEma8_0=p[:, 0] - pe8[:, 0], pmEma8_1=p[:, 1] - pe8[:, 1],
        pAtEv0=at_ev[:, 2], pAtEv1=at_ev[:, 3], pDriftEv0=p[:, 0] - at_ev[:, 2], pDriftEv1=p[:, 1] - at_ev[:, 3],
        pabsEma512=pabs_ema.sum(1), pRel0=np.abs(p[:, 0]) / (pabs_ema[:, 0] + .02), pRel1=np.abs(p[:, 1]) / (pabs_ema[:, 1] + .02),
        **{f'a{k}': a[:, k] for k in range(8)},
        rsEv=rs_ev, lrsEv=np.log1p(rs_ev), rsT0=np.log1p(rs_t0), rsT1=np.log1p(rs_t1), rsI1=np.log1p(rs_i1), rsEv1=np.log1p(rs_ev1), rsI0v=np.log1p(rs_i0v),
        prevGap=np.log1p(prevlen), rsEvOverPrev=np.log1p(rs_ev) - np.log1p(prevlen),
        ev50=wsum(ev, 50), ev200=wsum(ev, 200), ev1000=wsum(ev, 1000), ev5000=wsum(ev, 5000),
        tr20=wsum(trd0 | trd1, 20), tr100=wsum(trd0 | trd1, 100), trA100=wsum(trd0, 100), trB100=wsum(trd1, 100),
        i1c20=wsum(i1c, 20), i1c200=wsum(i1c, 200), ev1_200=wsum(ev1, 200), i1t200=wsum(i1t, 200), i0v20=wsum(i0v, 20), i0v200=wsum(i0v, 200),
        segTr=nev_seg_t, segV=nev_seg_v,
        row=np.arange(L, dtype=np.float32), nseg=seg.astype(np.float32), spread=sp,
        bb=bb, ba=ba, b2=b2, b3=b3, imb=(bb - ba) / (np.abs(bb) + np.abs(ba) + 1), dimb=bb - ba,
        bbDep=bb - at_ev[:, 0], baDep=ba - at_ev[:, 1], bbFromMax=bb - bmax, baFromMax=ba - amax,
        minQ=np.minimum(bb, ba), i1imb=(ib - ia) / (np.abs(ib) + np.abs(ia) + 1), i1min=np.minimum(ib, ia),
        imbEma64=ema((bb - ba) / (np.abs(bb) + np.abs(ba) + 1), 64), i1imbEma64=ema((ib - ia) / (np.abs(ib) + np.abs(ia) + 1), 64),
        **{f's0_{k}': s0[:, k] for k in range(11) if k not in (4, 7, 9)}, **{f's1_{k}': s1[:, k] for k in range(10)},
        a0ema64=ema(a[:, 0], 64), a0ema512=ema(a[:, 0], 512),
    )
    if not NAMES: NAMES.extend(F.keys())
    A = np.stack([np.asarray(v, np.float32).reshape(L) for v in F.values()], 1)[m]
    return i, A, np.flatnonzero(m), list(F.keys())

if __name__ == '__main__':
    if not os.path.exists(STD):
        Ps = np.stack([np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'] for s in range(300, 1001, 100)])   # (8,N,L,2) fp16
        out = np.lib.format.open_memmap(STD, 'w+', np.float16, Ps.shape[1:])
        for a_ in range(0, Ps.shape[1], 100): out[a_:a_ + 100] = Ps[:, a_:a_ + 100].astype(np.float32).std(0)
        out.flush(); del Ps, out; print('memstd done', flush=True)
    Y = np.load(D + 'valid_y.npy', mmap_mode='r'); B = np.load('/workspace/cx/plots/forensic_base.npy', mmap_mode='r')
    cl = np.load(D + 'lt_cluster_valid.npy'); sp = splits(); half = np.zeros(len(U), np.int8); half[sp['v2']] = 1
    with Pool(int(os.environ.get('NP', '16'))) as pool: res = pool.map(feats, range(len(U)), chunksize=4)
    names = res[0][3]
    F = np.concatenate([r[1] for r in res]); seq = np.concatenate([np.full(len(r[2]), r[0], np.int32) for r in res]); row = np.concatenate([r[2] for r in res]).astype(np.int32)
    y = np.asarray(Y[seq, row], np.float32); p = np.asarray(B[seq, row], np.float32)
    print('rows', F.shape, 'nan frac', np.isnan(F).mean(0).round(3).max(), flush=True)
    np.savez(OUT, F=F, names=np.array(names), y=y, p=p, seq=seq, row=row, reg=REG[seq].astype(np.int8), cl=cl[seq].astype(np.int8), half=half[seq], unit=U[seq])
