"""dp block: top states per regime (pooled i0 / i1 separately), P vectors, sign patterns relative to the rest state, main transitions (i0)."""
import numpy as np, sys
np.set_printoptions(linewidth=250, precision=3, suppress=True)
r = int(sys.argv[1]); K = int(sys.argv[2]) if len(sys.argv) > 2 else 24
P = np.load(f'/workspace/cx/qt3/P_r{r}.npy')
for nm, c0 in (('i0', 0), ('i1', 8)):
    X = np.round(P[:, c0:c0 + 4], 4); us, inv, cnt = np.unique(X, axis=0, return_inverse=True, return_counts=True); o = np.argsort(-cnt); rank = np.empty(len(us), int); rank[o] = np.arange(len(us)); sid = rank[inv.ravel()]
    print(f'=== regime {r} {nm}: distinct dp states {len(us)}; rest {us[o[0]]}')
    for k in o[:K]: print(f'  S{rank[k]:<3d} share {cnt[k] / len(X):.4f}  P {us[k]}  sign vs rest {np.sign(us[k] - us[o[0]]).astype(int)}')
    T = np.zeros((14, 14), int); a = sid[:-1]; b = sid[1:]; m = (a != b) & (a < 14) & (b < 14) & ((np.arange(len(a)) % 20000) != 19999); np.add.at(T, (a[m], b[m]), 1); print('transitions among top 14 (row -> next row):\n', T)
