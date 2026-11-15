"""r0 vs r3 (control), train fp16: curves E[t0 | imb = q] and E[t1 | imb = -q] (q in exact integer imbalance terms: (vb1 - va1) for small volumes), counts N(q) for both,
and the same conditioning on (vb1, va1) pairs: E[t0 | vb1=a, va1=b] vs E[t1 | vb1=b, va1=a] for the most frequent pairs."""
import numpy as np, sys, torch, collections
from scipy.special import ndtr
KN = np.arange(100.0); UN = np.array([.125, .241, .469, .657])
v4 = torch.load('/workspace/cx/runs/qtd_v4.pt', weights_only=False); L = v4['L'].numpy(); AV = v4['A'].numpy(); C0 = v4['c0'].numpy(); RK = v4['rank'].numpy(); SG = v4['sign'].numpy()
QV = np.stack([np.concatenate([[0], np.cumsum(np.exp(L[r]))]) + C0[r] for r in range(4)])
X_ = np.load('/workspace/cx/data/train_x.npy', mmap_mode='r'); Y_ = np.load('/workspace/cx/data/train_y.npy', mmap_mode='r'); un = np.load('/workspace/cx/data/train_unit.npy'); rg = np.argmin(np.abs(un[:, None] - UN[None]), 1)
for r in (0, 3):
    idx = np.flatnonzero(rg == r); idx = idx[np.linspace(0, len(idx) - 1, 60).astype(int)]; S = collections.defaultdict(lambda: np.zeros(4))
    for s in idx:
        X = np.asarray(X_[s, 99::2], np.float64); P = ndtr(X) * 99; y = np.asarray(Y_[s, 99::2], np.float64) / un[s]
        vb = np.round(SG[0][RK[0]][None] * (np.interp(P[:, 22:33], KN, QV[r]) @ AV[0])[:, RK[0]])[:, 0]; va = np.round(SG[1][RK[1]][None] * (np.interp(P[:, 33:44], KN, QV[r]) @ AV[1])[:, RK[1]])[:, 0]
        for a, b, t0, t1 in zip(vb.astype(int), va.astype(int), y[:, 0], y[:, 1]):
            S[(a, b)] += [t0, 1, t1, 0]
    pairs = sorted(S, key=lambda k: -S[k][1])[:2000]; D = []; W = []
    print(f'=== r{r}: most frequent (vb1, va1) pairs and E[t0 | (a, b)] vs E[t1 | (b, a)] (mirror state), ticks')
    shown = 0
    for (a, b) in pairs:
        if (b, a) not in S or S[(b, a)][1] < 500 or S[(a, b)][1] < 500: continue
        e0 = S[(a, b)][0] / S[(a, b)][1]; e1 = S[(b, a)][2] / S[(b, a)][1]; n = min(S[(a, b)][1], S[(b, a)][1]); D.append(e0 - e1); W.append(n)
        if shown < 14: print(f'   (vb1, va1) = ({a:4d}, {b:4d}) n {int(S[(a, b)][1]):6d} E[t0] {e0:+.3f} | mirror ({b:4d}, {a:4d}) n {int(S[(b, a)][1]):6d} E[t1] {e1:+.3f} | diff {e0 - e1:+.3f}'); shown += 1
    D = np.array(D); W = np.array(W); print(f'   weighted mean diff over {len(D)} pairs: {np.sum(D * W) / W.sum():+.3f}; share of pairs with diff < 0: {np.mean(D < 0):.3f}')
    # balance of states: N(a, b) vs N(b, a)
    asym = [(S[(a, b)][1] - S[(b, a)][1]) / (S[(a, b)][1] + S[(b, a)][1]) for (a, b) in pairs[:200] if (b, a) in S and a != b]; print(f'   state frequency asymmetry N(a,b) vs N(b,a) for top pairs: mean {np.mean(asym):+.3f} (|.| mean {np.mean(np.abs(asym)):.3f})', flush=True)
