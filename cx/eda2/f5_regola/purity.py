"""Is the label a deterministic function of the next N quote states (relative to current bid/ask)? Purity of label given key, tick grande."""
import numpy as np, sys, collections
sys.path.insert(0,'.'); from path import *
G = int(sys.argv[1]) if len(sys.argv) > 1 else 3
ids = np.nonzero(reg == G)[0][:150]
recs = []
for s in ids:
    x, y, sp, ev, bid, ask = path(s)
    e = np.flatnonzero(ev); e = e[e >= 99]
    # quote state after each event (relative), take label at event row (labels constant until next event)
    B = bid[e]; A = ask[e]; Y = y[e]
    for i in range(len(e) - 12):
        fut = tuple((int(B[i + j] - B[i]), int(A[i + j] - A[i])) for j in range(1, 13))
        recs.append((int(A[i] - B[i]), fut, (int(Y[i, 0]), int(Y[i, 1]))))
print('events', len(recs))
for N in (1, 2, 3, 4, 5, 6, 8, 10, 12):
    d = collections.defaultdict(collections.Counter)
    for s0, fut, lab in recs: d[(s0, fut[:N])][lab] += 1
    pur = sum(c.most_common(1)[0][1] for c in d.values()) / len(recs)
    print(f'N={N:2d} keys {len(d):6d} purity {pur:.4f}')
