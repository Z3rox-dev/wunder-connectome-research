"""Triple-barrier hypothesis: long entered at ask0 -> stopped (value -(s0+2)) if bid <= bid0-2 within horizon, else max bid within horizon - ask0.
Short symmetric. Horizon in events (H_e) or rows (H_r). Accuracy vs labels at event rows, tick grande."""
import numpy as np, sys, collections
sys.path.insert(0,'.'); from path import *
G = int(sys.argv[1]) if len(sys.argv) > 1 else 3
STOP = int(sys.argv[2]) if len(sys.argv) > 2 else 2
ids = np.nonzero(reg == G)[0][:60]
def legs(B, A, i, j_end):
    b0, a0 = B[i], A[i]; fb = B[i + 1:j_end + 1]; fa = A[i + 1:j_end + 1]
    # long
    st = np.flatnonzero(fb <= b0 - STOP)
    if len(st): lv = (b0 - STOP) - a0
    else: lv = max(b0, fb.max() if len(fb) else b0) - a0
    st = np.flatnonzero(fa >= a0 + STOP)
    if len(st): sv = b0 - (a0 + STOP)
    else: sv = b0 - min(a0, fa.min() if len(fa) else a0)
    return lv, sv
res = collections.defaultdict(lambda: [0, 0, 0, 0])
for s in ids:
    x, y, sp, ev, bid, ask = path(s)
    e = np.flatnonzero(ev); e = e[e >= 99]
    B = bid[e]; A = ask[e]; Y = y[e]; n = len(e)
    for i in range(0, n - 400, 3):
        lab = (Y[i, 0], Y[i, 1]); run = max(lab) > 0
        for H in (1, 2, 3, 5, 10, 20, 50, 100, 200, 400):
            lv, sv = legs(B, A, i, i + H)
            r = res[H]; ok = (lv == lab[0]) and (sv == lab[1])
            r[0] += ok; r[1] += 1
            if run: r[2] += ok; r[3] += 1
for H in sorted(res):
    r = res[H]; print(f'H_events={H:4d} acc all {r[0]/r[1]:.3f}  acc runs {r[2]/max(r[3],1):.3f}')
