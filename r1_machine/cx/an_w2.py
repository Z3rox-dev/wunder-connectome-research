import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
from fbm import *
names = ['TQU', 'STW4T_s96', 'STQU_s96']; MOM = moments(names); K = len(names)
W = MOM[:, :, :, K + 1, K + 1].sum((1, 2))
def stats(A, j):      # weighted slope of y on p, means, for prediction j, per target
    out = []
    for k in (0, 1):
        a = A[k]; s = a[K + 1, K + 1]; sp = a[j, K + 1] / s; sy = a[K, K + 1] / s; cov = a[j, K] / s - sp * sy; vp = a[j, j] / s - sp ** 2; vy = a[K, K] / s - sy ** 2
        out.append((cov / vp, sy, sp, np.sqrt(vy), np.sqrt(vp), cov / np.sqrt(vp * vy)))
    return out
for r in range(4):
    j = 1 if r else 2; s = np.flatnonzero(sel(r, V2)); o = np.argsort(-W[s]); n = len(s)
    print(f'--- r{r} ({names[j]}), sequences sorted by weight, quintiles (heaviest first): slope y~p | mean_w y | mean_w p | sd_w y | sd_w p | corr   (t0 ; t1)')
    for q in range(5):
        m = np.zeros(N, bool); m[s[o[q * n // 5:(q + 1) * n // 5]]] = True; st = stats(agg(MOM, m), j); share = W[m].sum() / W[s].sum()
        print(f'   q{q + 1} weight share {share:.3f}: ' + ' ; '.join(f'{a:.3f} | {b:+.3f} | {c:+.3f} | {d:.3f} | {e:.3f} | {f:.3f}' for a, b, c, d, e, f in st))
    st = stats(agg(MOM, sel(r, V2)), j); print('   all: ' + ' ; '.join(f'{a:.3f} | {b:+.3f} | {c:+.3f} | {d:.3f} | {e:.3f} | {f:.3f}' for a, b, c, d, e, f in st))
