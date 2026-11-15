import numpy as np, sys, collections
sys.path.insert(0,'.'); from path import *
def first_pass(v, thr_fn, T):
    pass
G = int(sys.argv[1]) if len(sys.argv) > 1 else 3
ids = np.nonzero(reg == G)[0][:25]
C = collections.Counter(); K = collections.Counter()
for s in ids:
    x, y, sp, ev, bid, ask = path(s)
    T = len(y)
    # next-time arrays: for each row t, first future row (>t) where bid >= bid[t]+2 ; where ask <= ask[t]-2
    # brute force over sampled rows
    rows = np.arange(99, T - 1, 13)
    cb = np.maximum.accumulate(bid[::-1])[::-1]
    for t in rows:
        fb = bid[t + 1:]; fa = ask[t + 1:]
        up = np.flatnonzero(fb >= bid[t] + 2); dn = np.flatnonzero(fa <= ask[t] - 2)
        u = up[0] if len(up) else 10**9; d = dn[0] if len(dn) else 10**9
        first = 'up2' if u < d else ('dn2' if d < u else 'none')
        lab = tuple(y[t]); s0 = sp[t]
        kind = 'touch' if max(lab) <= 0 else ('runUP' if lab[0] > 0 else 'runDN')
        C[(s0, kind, first)] += 1
        if kind == 'runUP' and first == 'up2':
            # winner k vs max bid reached before ask drops 2 below running max? record candidates
            seg_end = d if d < 10**9 else T - t - 1
            K[('k=max_bid_before_dn2-ask0', lab[0] == fb[:seg_end].max() - ask[t])] += 1
            # zigzag: max bid before bid retraces 2 from running max
            rm = np.maximum.accumulate(fb); br = np.flatnonzero(fb <= rm - 2)
            e2 = br[0] if len(br) else len(fb)
            K[('k=zz2peak', lab[0] == fb[:e2].max() - ask[t])] += 1
            br1 = np.flatnonzero(fb <= rm - 1); e1 = br1[0] if len(br1) else len(fb)
            K[('k=zz1peak', lab[0] == fb[:e1].max() - ask[t])] += 1
for k in sorted(C, key=lambda k: -C[k])[:18]: print(k, C[k])
print(sorted(K.items()))
