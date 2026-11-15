"""Window end for up-labels in a regime: case A (zz1-consistent: bid dips below M* before exceeding it) vs case B (exceeds without dip = window ended early).
Compare elapsed rows / events / real time (sum exp(3*a0)) from the start event to: A -> first dip; B -> first exceed. If B's are all beyond a cap H, the window has a horizon."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx/eda2/f5_regola'); from path import path, reg
G = int(sys.argv[1]) if len(sys.argv) > 1 else 3
ids = np.nonzero(reg == G)[0][:150]
A_r, A_e, A_t, B_r, B_e, B_t = [], [], [], [], [], []
for s in ids:
    x, y, sp, ev, bid, ask = path(s)
    tt = np.cumsum(np.exp(3 * x[:, 104].astype(np.float64)))
    e = np.flatnonzero(ev); e = e[e >= 99]
    B = bid[e]; A = ask[e]; Y = y[e]; n = len(e)
    for i in range(0, n - 1):
        t0, t1 = Y[i]
        if t0 < 0 or t0 - t1 <= 0: continue
        M = A[i] + t0; fb = B[i + 1:]
        r = np.flatnonzero(fb >= M)
        if not len(r): continue
        j1 = r[0]; ex = np.flatnonzero(fb[j1:] > M); dp = np.flatnonzero(fb[j1:] < M)
        jx = j1 + ex[0] if len(ex) else 10**9; jd = j1 + dp[0] if len(dp) else 10**9
        if jd < jx:
            j = jd; A_r.append(e[i + 1 + j] - e[i]); A_e.append(j + 1); A_t.append(tt[e[i + 1 + j]] - tt[e[i]])
        elif jx < 10**9:
            j = jx; B_r.append(e[i + 1 + j] - e[i]); B_e.append(j + 1); B_t.append(tt[e[i + 1 + j]] - tt[e[i]])
q = [5, 25, 50, 75, 95]
print(f'A (zz1-consistent) n={len(A_r)}  B (ended early) n={len(B_r)}  share B {len(B_r)/(len(A_r)+len(B_r)):.3f}')
for nm, a, b in (('rows', A_r, B_r), ('events', A_e, B_e), ('time', A_t, B_t)):
    print(f'{nm:6s} A->dip pct {np.round(np.percentile(a, q), 1)} | B->exceed pct {np.round(np.percentile(b, q), 1)}')
# minimal B values: is there a hard lower bound?
for nm, b in (('rows', B_r), ('events', B_e), ('time', B_t)):
    print(nm, 'B smallest', np.round(np.sort(b)[:10], 2))
