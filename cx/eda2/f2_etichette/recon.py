"""Reconstruct absolute bid/ask path (in ticks) and the implied reference price P from labels, assuming P constant across an event
whenever the label delta is consistent with a one-side move given the decoded spread change."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx/eda2/f2_etichette')
from spread_tab import seq, f, U
def recon(g):
    y, s, ev, m, pid, touch = seq(g)
    T = len(y); e = np.flatnonzero(ev); e = e[e > 0]
    b = np.zeros(T, int); a = np.zeros(T, int); a[:] = s[0]
    pchg = np.zeros(T, bool); amb = 0
    bb, aa = 0, s[0]
    last = 0
    for k in e:
        b[last:k] = bb; a[last:k] = aa
        ds = s[k] - s[k - 1]; d0, d1 = y[k] - y[k - 1]
        # P const => d0 = -da, d1 = db, da - db = ds
        da, db = -d0, d1
        if da - db == ds:
            pass
        else:
            pchg[k] = True
            # minimal move consistent with ds: prefer single-side one-tick move; side chosen by label sign heuristic
            if ds > 0: da, db = (ds, 0) if d0 <= d1 else (0, -ds)
            elif ds < 0: da, db = (ds, 0) if d0 >= d1 else (0, -ds)
            else: da = db = 0; amb += 1
        bb += db; aa += da; last = k
    b[last:] = bb; a[last:] = aa
    # implied P
    P = np.where(y[:, 0] > 0, a + y[:, 0], b - y[:, 1])
    return dict(y=y, s=s, ev=ev, m=m, b=b, a=a, P=P, pchg=pchg, e=e, sp_ok=(a - b == s))
if __name__ == '__main__':
    r = recon(3)
    print('spread consistency', r['sp_ok'].mean(), 'P-change events', r['pchg'].sum(), 'of', len(r['e']))
    y, b, a, P, e, pc = r['y'], r['b'], r['a'], r['P'], r['e'], r['pchg']
    for k in e[:120]:
        print(k, 'b', b[k], 'a', a[k], 'y', y[k], 'P', P[k], 'PCHG' if pc[k] else '', 'scored' if r['m'][k] else '')
