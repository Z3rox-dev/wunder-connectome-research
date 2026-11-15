"""r3 (or REG): anatomy of quote changes with the exact decode.  A quote change A leaves the quote in state Q1 (from Q0).  What is the NEXT quote change B: back to Q0 (refill), the other side follows (real move), or else?
and how long (rows / time units) the intermediate state lasts.   usage: qcpair.py REG NSEQ"""
import numpy as np, sys, os
sys.path.insert(0, '/workspace/cx'); os.chdir('/workspace/cx')
from ob0 import load, decode, gaps, RV
from mirror import Mirror
REG = int(sys.argv[1]); NS = int(sys.argv[2]); MR = Mirror(); rs = np.random.RandomState(5)
r_ = np.random.RandomState(0); r_.permutation(10607); vp = r_.permutation(1873); V2 = np.sort(vp[936:]); seqs = rs.choice([s for s in V2 if RV[s] == REG], NS, replace=False)
M = np.load('/workspace/cx/data/valid_m.npy', mmap_mode='r')
cnt = {}; dur_rows = {}; dur_t = {}; nq = 0; nrow = 0; sp_hist = np.zeros(8); sc_sp = np.zeros(8); settled = 0
for s in seqs:
    x = load(s); d = decode(x, REG, MR); g = gaps(x, REG); bid = d['bid']; ask = d['ask']; m = np.asarray(M[s]); L = len(bid); nrow += L
    sp = np.clip(ask - bid, 0, 7); sp_hist += np.bincount(sp, minlength=8); sc_sp += np.bincount(sp[m], minlength=8)
    ch = np.flatnonzero((bid[1:] != bid[:-1]) | (ask[1:] != ask[:-1])) + 1; nq += len(ch)
    for i in range(len(ch) - 1):
        a = ch[i]; b = ch[i + 1]; q0 = (bid[a - 1], ask[a - 1]); q1 = (bid[a], ask[a]); q2 = (bid[b], ask[b])
        if q0[1] - q0[0] != 1: kind0 = 'start spread>1'
        else: kind0 = 'start spread 1'
        if q2 == q0: k = 'back to the old quote'
        elif q2[1] - q2[0] == 1 and q1[1] - q1[0] == 2 and (q2[0] - q0[0]) == (q2[1] - q0[1]) and abs(q2[0] - q0[0]) == 1: k = 'other side follows (1-tick move)'; settled += kind0 == 'start spread 1'
        else: k = 'other'
        key = (kind0, 'A widens to 2' if (q1[1] - q1[0] == 2) else ('A keeps spread' if q1[1] - q1[0] == q0[1] - q0[0] else 'A other'), k); cnt[key] = cnt.get(key, 0) + 1
        dur_rows.setdefault(key, []).append(b - a); tt = g[a + 1:b + 1]; dur_t.setdefault(key, []).append(tt.sum() if (tt >= 0).all() else -1)
tot = sum(cnt.values()); print(f'r{REG}: {NS} sequences, rows {nrow}, quote changes {nq} ({nq / nrow:.3f} per row), 1-tick settled moves from spread 1: {settled} ({settled / NS:.0f} per sequence)')
print('spread (ticks) share of rows: ' + ' '.join(f'{k}:{sp_hist[k] / nrow:.4f}' for k in range(1, 6)) + ' | share of scored rows: ' + ' '.join(f'{k}:{sc_sp[k] / max(sc_sp.sum(), 1):.4f}' for k in range(1, 6)))
print(f'{"state before A":16s} {"A":16s} {"next quote change B":34s} share  rows A->B (median, 90%)  time units A->B (median, 10%-90%) share undecoded')
for key, c in sorted(cnt.items(), key=lambda kv: -kv[1])[:12]:
    dr = np.array(dur_rows[key]); dt = np.array(dur_t[key]); ok = dt >= 0
    print(f'{key[0]:16s} {key[1]:16s} {key[2]:34s} {c / tot:.3f}   {np.median(dr):.0f}, {np.quantile(dr, .9):.0f}                {np.median(dt[ok]) if ok.any() else -1:.0f}, {np.quantile(dt[ok], .1) if ok.any() else -1:.0f}-{np.quantile(dt[ok], .9) if ok.any() else -1:.0f}        {1 - ok.mean():.2f}')
