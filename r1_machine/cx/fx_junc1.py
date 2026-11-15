"""junction leak size (simulation on valid chains): for a piece B whose predecessor A is known, the label at B's first rows equals A's last label until the first i0 quote change in B.
(1) check label continuity A[19999] vs B[0];  (2) how many rows / scored weight lie before the k-th i0 quote change of B;
(3) honest V2 score of NAME with predictions replaced by A's last label on rows before the FIRST quote change (no decoding needed)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
NAME = sys.argv[1] if len(sys.argv) > 1 else 'HONQ_k'
succ = np.load('/dev/shm/fx_chain_valid.npy'); pred = -np.ones(N, np.int64); pred[succ[succ >= 0]] = np.flatnonzero(succ >= 0)
X = np.load(D + 'valid_x.npy', mmap_mode='r'); Y = np.load(D + 'valid_y.npy', mmap_mode='r'); M = np.load(D + 'valid_m.npy', mmap_mode='r'); P = np.load(PRED + NAME + '.npy', mmap_mode='r')
inV2 = np.zeros(N, bool); inV2[V2] = True
# (1) continuity
B = np.flatnonzero(pred >= 0); eq = []; ev0 = []
for b in B:
    a = pred[b]; ya = np.asarray(Y[a, 19999]).astype(np.float32); yb = np.asarray(Y[b, 0]).astype(np.float32); eq.append(np.abs(ya - yb).max() < 1e-3); ev0.append(float(X[b, 0, 110]) < -5)
eq = np.array(eq); ev0 = np.array(ev0)
print(f'links {len(B)}: label(A last) == label(B first): {eq.mean():.4f};  when B[0] is not an i0 quote event: {eq[~ev0].mean():.4f} (n {int((~ev0).sum())});  when it is: {eq[ev0].mean():.4f} (n {int(ev0.sum())})')
# (2)+(3)
tot = np.zeros((4, 2, 3, 3)); totj = {k: np.zeros((4, 2, 3, 3)) for k in ('first',)}; stat = np.zeros((4, 6))
for s in V2:
    r = RV[s]; m = np.asarray(M[s]).copy(); m[:WARM] = False
    y = np.clip(np.asarray(Y[s]).astype(np.float64), -2, 2); p = np.clip(np.asarray(P[s]).astype(np.float64), -2, 2); pj = p.copy()
    if pred[s] >= 0:
        ev = np.asarray(X[s, :, 110]).astype(np.float32) < -5; first = int(np.argmax(ev)) if ev.any() else L
        ya = np.clip(np.asarray(Y[pred[s], 19999]).astype(np.float64), -2, 2)
        pj[:first] = ya; q = np.zeros(L, bool); q[:first] = True; q &= m
        stat[r] += [1, first, q.sum(), np.abs(y[q]).sum(), 0, 0]
    stat[r, 4] += 1; stat[r, 5] += np.abs(y[m]).sum()
    for k in (0, 1):
        w = np.abs(y[m, k])
        for PP, T in ((p, tot), (pj, totj['first'])):
            Xc = np.stack([PP[m, k], y[m, k], np.ones(m.sum())], 1); T[r, k] += (Xc * w[:, None]).T @ Xc
print('per regime: V2 pieces with a known predecessor / all, mean rows before the first quote change, scored rows there, share of the regime weight')
for r in range(4): print(f'  r{r}: {int(stat[r, 0])}/{int(stat[r, 4])}  rows {stat[r, 1] / max(stat[r, 0], 1):.0f}  scored {stat[r, 2] / max(stat[r, 0], 1):.1f}  weight share {stat[r, 3] / stat[r, 5]:.5f}')
print('honest V2 score: base %.5f  with junction-hold-until-first-quote-change %.5f' % (corr(tot.sum(0), [1.0]), corr(totj['first'].sum(0), [1.0])))
for r in range(4): print(f'  r{r}: {corr(tot[r], [1.0]):.5f} -> {corr(totj["first"][r], [1.0]):.5f}')
