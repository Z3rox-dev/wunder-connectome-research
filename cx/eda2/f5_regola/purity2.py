import numpy as np, sys, collections
sys.path.insert(0,'.'); from path import *
G = int(sys.argv[1]) if len(sys.argv) > 1 else 3
ids = np.nonzero(reg == G)[0][:150]
recs = []
for s in ids:
    x, y, sp, ev, bid, ask = path(s)
    e = np.flatnonzero(ev); e = e[e >= 99]
    B = bid[e]; A = ask[e]; Y = y[e]
    for i in range(len(e) - 40):
        fut = tuple((int(B[i + j] - B[i]), int(A[i + j] - A[i])) for j in range(1, 41))
        recs.append((int(A[i] - B[i]), fut, (int(Y[i, 0]), int(Y[i, 1]))))
kind = lambda l: 'touch' if max(l) <= 0 else 'run'
for K in ('touch', 'run'):
    R = [r for r in recs if kind(r[2]) == K]
    out = []
    for N in (1, 2, 3, 5, 10, 20, 40):
        d = collections.defaultdict(collections.Counter)
        for s0, fut, lab in recs: d[(s0, fut[:N])][lab] += 1
        ok = sum(d[(s0, fut[:N])].most_common(1)[0][0] == lab for s0, fut, lab in R) / len(R)
        out.append(f'N{N}:{ok:.3f}')
    print(K, len(R), ' '.join(out))
# examples: run rows, show next 8 states
c = 0
for s0, fut, lab in recs:
    if kind(lab) == 'run' and c < 25:
        print(s0, lab, fut[:10]); c += 1
