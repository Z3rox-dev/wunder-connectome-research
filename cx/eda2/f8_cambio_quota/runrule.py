"""For up-labelled event intervals (t0 >= 0) in a regime: M* = ask0 + t0 (implied exit price of the long). j1 = first future event where bid reaches M*,
j2 = first future event where bid exceeds M*. Window end must lie in [j1, j2). Inspect what happens between: min bid relative to M*, rows/events elapsed."""
import numpy as np, sys, collections
sys.path.insert(0, '/workspace/cx/eda2/f5_regola'); from path import path, reg
G = int(sys.argv[1]) if len(sys.argv) > 1 else 3
ids = np.nonzero(reg == G)[0][:120]
C = collections.Counter(); ev_j1 = []; rows_j1 = []; dd = collections.Counter(); dd_touch = collections.Counter()
for s in ids:
    x, y, sp, ev, bid, ask = path(s)
    e = np.flatnonzero(ev); e = e[e >= 99]
    B = bid[e]; A = ask[e]; Y = y[e]; n = len(e)
    for i in range(0, n - 1):
        t0, t1 = Y[i]
        if t0 < 0 or t0 - t1 <= 0: continue
        M = A[i] + t0; fb = B[i + 1:]
        r = np.flatnonzero(fb >= M)
        if not len(r): C['never_reach'] += 1; continue
        j1 = r[0]; ex = np.flatnonzero(fb > M); j2 = ex[0] if len(ex) else len(fb)
        C['ok'] += 1
        seg = fb[j1:j2]; mn = seg.min() - M if len(seg) else 0
        # also min bid between i and j1 relative to bid0 (adverse excursion before reaching)
        pre = fb[:j1 + 1].min() - B[i]
        key = 'touch' if t0 == 0 else 'run'
        (dd if key == 'run' else dd_touch)[(int(max(mn, -4)), int(max(pre, -4)), j2 == len(fb))] += 1
        ev_j1.append(j1); rows_j1.append(e[i + 1 + j1] - e[i])
print(C)
print('j1 events quantiles', np.percentile(ev_j1, [10, 50, 90, 99]), 'rows', np.percentile(rows_j1, [10, 50, 90, 99]))
print('RUN rows: (min bid after reaching M* until exceed, rel. M*; min bid before reaching rel. bid0; never exceeded) -> count')
for k, v in sorted(dd.items(), key=lambda kv: -kv[1])[:15]: print('  ', k, v)
print('TOUCH rows:')
for k, v in sorted(dd_touch.items(), key=lambda kv: -kv[1])[:15]: print('  ', k, v)
