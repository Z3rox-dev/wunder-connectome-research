import numpy as np
from common import load

def wcorr(y, p):
    y = np.asarray(y, np.float64).ravel()
    p = np.asarray(p, np.float64).ravel()
    w = np.clip(np.abs(y), 1e-4, 5.0)
    ws = w.sum()
    if ws <= 0: return 0.0
    ym = (w * y).sum() / ws
    pm = (w * p).sum() / ws
    dy = y - ym; dp = p - pm
    den = np.sqrt((w * dy * dy).sum() * (w * dp * dp).sum())
    return float((w * dy * dp).sum() / (den + 1e-12))

VX, VY = load('valid')
VM = np.load('/workspace/cx/data/valid_m.npy')
c = np.load('/workspace/cx/runs/regime_clf.npz')

# Mid-price proxy: average of best bid (col 0) and best ask (col 6)
mid = 0.5 * (VX[:, :, 0].astype(np.float64) + VX[:, :, 6].astype(np.float64))

print("=== 1. Correlation of y_t (t0, t1) with future mid-price return (mid_{t+k} - mid_t) ===")
for k in [1, 2, 3, 5, 8, 10, 12, 15, 20, 30, 50, 80, 100]:
    dm = mid[:, k:] - mid[:, :-k]
    y0 = VY[:, :-k, 0]
    y1 = VY[:, :-k, 1]
    m0 = VM[:, :-k] > 0
    c0 = wcorr(y0[m0], dm[m0])
    c1 = wcorr(y1[m0], dm[m0])
    print(f"k={k:3d}: wcorr(y0, mid_{{t+{k}}}-mid_t) = {c0:+.5f} | wcorr(y1, mid_{{t+{k}}}-mid_t) = {c1:+.5f}")

print("\n=== 2. Best single feature change (x_{t+k, j} - x_{t, j}) or level x_{t+k, j} correlating with y_{t, 0} and y_{t, 1} ===")
for k in [1, 2, 5, 10, 20, 50]:
    best_dx0 = (0.0, -1); best_x0 = (0.0, -1)
    best_dx1 = (0.0, -1); best_x1 = (0.0, -1)
    m0 = VM[:, :-k] > 0
    y0 = VY[:, :-k, 0][m0]
    y1 = VY[:, :-k, 1][m0]
    for j in range(112):
        dx = (VX[:, k:, j].astype(np.float32) - VX[:, :-k, j].astype(np.float32))[m0]
        xj = VX[:, k:, j].astype(np.float32)[m0]
        cdx0 = float(wcorr(y0, dx)); cx0 = float(wcorr(y0, xj))
        cdx1 = float(wcorr(y1, dx)); cx1 = float(wcorr(y1, xj))
        if abs(cdx0) > abs(best_dx0[0]): best_dx0 = (cdx0, j)
        if abs(cx0) > abs(best_x0[0]): best_x0 = (cx0, j)
        if abs(cdx1) > abs(best_dx1[0]): best_dx1 = (cdx1, j)
        if abs(cx1) > abs(best_x1[0]): best_x1 = (cx1, j)
    print(f"k={k:3d}: y0 best dx=({best_dx0[1]:3d}, {best_dx0[0]:+.4f}) x=({best_x0[1]:3d}, {best_x0[0]:+.4f}) | y1 best dx=({best_dx1[1]:3d}, {best_dx1[0]:+.4f}) x=({best_x1[1]:3d}, {best_x1[0]:+.4f})")
