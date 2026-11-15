"""Regression slope of the label on the prediction (optimal amplitude) per regime, on the hold pieces (train period) and on V2 (valid period), honest nets.
In a pooled weighted Pearson every group should be scaled by its own slope; different slopes between the two periods mean a state-dependent amplitude would raise the pooled score.
usage: fx_slope.py NAME [NAME ...]"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj, fbm
for n in sys.argv[1:]:
    MH = fx_hj.moments(['T_' + n]); MV = fbm.moments([n]); v2 = np.sort(fbm.V2); out = []
    for r in range(4):
        row = []
        for M, sel in ((MH, fx_hj.RH == r), (MV, None)):
            if sel is None:
                idx = v2[fbm.RV[v2] == r]; A = M[idx].sum(0).sum(0)
            else: A = M[sel].sum(0).sum(0)
            sl = []; cr = []
            for k in (0, 1):
                a = A[k]; s = a[2, 2]; cov = a[0, 1] / s - a[0, 2] * a[1, 2] / s ** 2; vp = a[0, 0] / s - (a[0, 2] / s) ** 2; vy = a[1, 1] / s - (a[1, 2] / s) ** 2; sl.append(cov / vp); cr.append(cov / np.sqrt(vp * vy))
            row.append((float(np.mean(sl)), float(np.mean(cr)), float(A[:, 2, 2].sum())))
        out.append(row)
    print(n)
    for r in range(4): (sh, ch, wh), (sv, cv, wv) = out[r]; print(f'  r{r}: hold slope {sh:.3f} (corr {ch:.4f})   V2 slope {sv:.3f} (corr {cv:.4f})   ratio V2/hold {sv / sh:.3f}')
