"""(a) purity of the run rule loser = -(s+2); (b) P(scored) by decoded spread and by rows since event; (c) end-of-sequence behaviour;
(d) causal 'pivot' baseline: P_hat = last emptied best level, labels from the rule, WP on scored rows (large tick)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx/eda2/f2_etichette')
from recon import recon, U
def wp(y, p):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); w = np.abs(y); s = w.sum(); my, mp = (w*y).sum()/s, (w*p).sum()/s
    return (w*(y-my)*(p-mp)).sum()/np.sqrt((w*(y-my)**2).sum()*(w*(p-mp)**2).sum())
for u in (0.657, 0.469, 0.241, 0.125):
    ids = np.flatnonzero(np.abs(U - u) < .01)[:30]
    pur = []; ms = {}; since_m = {}; endst = []; Yt = []; Yh = []; Ytm=[]; Yhm=[]
    for g in ids:
        r = recon(g); y, s, m, b, a, P, ev = r['y'], r['s'], r['m'], r['b'], r['a'], r['P'], r['ev']
        T = len(y); rows = np.arange(99, T)
        run = y.max(1) > 0; los = np.where(y[:, 0] > 0, y[:, 1], y[:, 0])
        pur.append(np.c_[run[rows], (los == -(s + 2))[rows]])
        for sp in range(1, 6):
            k = (s[rows] == sp); ms.setdefault(sp, []).append((m[rows][k].sum(), k.sum()))
        last = np.maximum.accumulate(np.where(ev, np.arange(T), 0)); since = np.arange(T) - last
        for lo, hi in ((0, 1), (1, 2), (2, 5), (5, 20), (20, 100), (100, 10**6)):
            k = (since[rows] >= lo) & (since[rows] < hi); since_m.setdefault((lo, hi), []).append((m[rows][k].sum(), k.sum()))
        endst.append([run[T-1000:].mean(), run[5000:15000].mean(), m[T-1000:].mean(), m[5000:15000].mean(), (y[T-200:].max(1) > 0).mean()])
        # pivot baseline
        Lr = np.zeros(T); cur = (a[0] + b[0]) / 2
        for t in range(1, T):
            da = a[t] - a[t-1]; db = b[t] - b[t-1]
            if da > 0: cur = a[t-1] + da - 1
            elif db < 0: cur = b[t-1] + db + 1
            Lr[t] = cur
        Ph = Lr; t0h = np.where(Ph > a, Ph - a, np.where(Ph < b, -(s + 2), Ph - a)); t1h = np.where(Ph < b, b - Ph, np.where(Ph > a, -(s + 2), b - Ph))
        Yt.append(y[rows] * u); Yh.append(np.c_[t0h, t1h][rows] * u); Ytm.append(y[rows][m[rows]] * u); Yhm.append(np.c_[t0h, t1h][rows][m[rows]] * u)
    pur = np.concatenate(pur); print(f'unit {u}: run rows {pur[:,0].mean():.3f}; loser==-(s+2) on run rows {pur[pur[:,0]==1,1].mean():.4f}')
    print('   P(scored | spread):', {sp: (round(sum(x for x, _ in v)/max(1, sum(n for _, n in v)), 4), round(sum(n for _, n in v)/pur.shape[0], 3)) for sp, v in ms.items()})
    print('   P(scored | rows since i0 event):', {k: round(sum(x for x, _ in v)/max(1, sum(n for _, n in v)), 4) for k, v in since_m.items()})
    e = np.array(endst).mean(0); print(f'   run share last1000 {e[0]:.3f} vs middle {e[1]:.3f}; scored last1000 {e[2]:.3f} vs middle {e[3]:.3f}; run share last200 {e[4]:.3f}')
    Yt, Yh, Ytm, Yhm = map(np.concatenate, (Yt, Yh, Ytm, Yhm))
    print(f'   pivot baseline WP all rows {np.mean([wp(Yt[:,i], Yh[:,i]) for i in range(2)]):.4f} scored {np.mean([wp(Ytm[:,i], Yhm[:,i]) for i in range(2)]):.4f}; exact label match scored {np.mean(np.all(np.round(Ytm/u)==np.round(Yhm/u),1)):.3f}', flush=True)
