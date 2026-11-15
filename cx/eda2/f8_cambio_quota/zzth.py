"""Zigzag reversal threshold per regime: share of up-labels where bid exceeds M* (=ask0+t0) before retracing >= th ticks below M* (violations).
If the window is a zigzag with reversal th, violations ~0 at the right th (too small th -> also 'reach' fails? we report both)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx/eda2/f5_regola'); from path import path, reg, U
G = int(sys.argv[1]); ids = np.nonzero(reg == G)[0][:100]
recs = []
for s in ids:
    x, y, sp, ev, bid, ask = path(s)
    e = np.flatnonzero(ev); e = e[e >= 99]; B = bid[e]; A = ask[e]; Y = y[e]
    for i in range(0, len(e) - 1, 2):
        t0, t1 = Y[i]
        if t0 < 0 or t0 - t1 <= 0: continue
        M = A[i] + t0; fb = B[i + 1:]; r = np.flatnonzero(fb >= M)
        if not len(r): continue
        recs.append((fb[r[0]:], M))
print(f'regime {G} tick {U[ids[0]]:.3f} n={len(recs)}')
for th in (1, 2, 3, 4, 5, 6, 8):
    viol = 0
    for seg, M in recs:
        ex = np.flatnonzero(seg > M); dp = np.flatnonzero(seg <= M - th)
        jx = ex[0] if len(ex) else 10**9; jd = dp[0] if len(dp) else 10**9
        viol += jx < jd
    print(f'  th={th} ticks ({th * U[ids[0]]:.3f} units): violation share {viol / len(recs):.3f}')
