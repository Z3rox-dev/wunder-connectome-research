"""a0 decode v4: integer knots, best-share candidate per bin (share of interior values integer), tolerance from float32 rounding of the quantile p/99.
usage: dtsolve4.py R N0  -> dt_map_r{R}.npz (N knots, z, dt, cnt, resolved flag)"""
import numpy as np, sys
from scipy.special import ndtr
R = int(sys.argv[1]); N0 = float(sys.argv[2]) if len(sys.argv) > 2 else None; MAXK = int(sys.argv[3]) if len(sys.argv) > 3 else 99; d = np.load(f'ext_vals_r{R}.npz'); z = d['v0'].astype(np.float64); cnt = d['c0']; p = ndtr(z) * 99; n = len(p)
dp = 99 * np.spacing((p / 99).astype(np.float32)).astype(np.float64)        # float32 rounding of the quantile
EPS = 3e-5
def best_knot(Nk, k, I, lo, hi):
    f = p[I] - k; lNk = np.log(Nk); out = []
    for ch in np.array_split(np.arange(lo, hi + 1, dtype=np.float64), max(1, (hi - lo) // 20000 + 1)):
        s = np.log(ch) - lNk; dt = np.exp(lNk + f[None, :] * s[:, None]); tol = np.clip(3 * dt * s[:, None] * dp[I][None, :], 0.01, 0.45)
        out.append((ch, (np.abs(dt - np.round(dt)) < tol).mean(1), np.median(tol, 1)))
    c = np.concatenate([o[0] for o in out]); sh = np.concatenate([o[1] for o in out]); tl = np.concatenate([o[2] for o in out]); b = int(np.argmax(sh >= sh.max() - 1e-12))   # smallest candidate with the best share
    rest = np.r_[sh[:b], sh[b + 1:]]; return c[b], sh[b], (rest.max() if len(rest) else 0.0), tl[b]
N = np.full(100, np.nan); N[0] = N0; dts = np.full(n, np.nan); resolved = np.zeros(n, bool); k = 0; i = 0; log = []
while i < n and p[i] < EPS: dts[i] = N0; resolved[i] = True; i += 1
while i < n and k < MAXK:
    j = i
    while j < n and p[j] < k + 1 - EPS: j += 1
    I = np.arange(i, j)
    if len(I) == 0:
        m = p[j]; lo = k + 1; hi = int(round(2 * m - lo))
        N[lo:hi + 1] = N[k] + 1; dts[j] = N[k] + 1; resolved[j] = True; log.append(f'bin {k}: tie block {lo}..{hi} value {N[k] + 1:.0f}'); k = hi; i = j + 1; continue
    prev = np.log(N[k] / N[k - 1]) if k > 0 else 2.0; hi_c = int(min(N[k] * np.exp(max(prev, 0.05) * 6) + 20, N[k] * 30 + 1000))
    c, sh, sh2, tl = best_knot(N[k], k, I, int(N[k]) + 1, hi_c)
    ok = sh >= 0.98 and (sh - sh2 >= 0.3 or len(I) <= 4 or (len(I) >= 500 and sh >= 0.995 and sh - sh2 >= 0.05))
    dt = np.exp(np.log(N[k]) + (p[I] - k) * (np.log(c) - np.log(N[k]))); dts[I] = dt; resolved[I] = ok; N[k + 1] = c
    log.append(f'bin {k}: interior {len(I)}, N_k {N[k]:.0f} -> N_k+1 {c:.0f}, integer share {sh:.4f} (2nd {sh2:.4f}), median tol {tl:.3f}, {"OK" if ok else "UNRESOLVED"}')
    k += 1; i = j
    if i < n and abs(p[i] - k) < EPS: dts[i] = N[k]; resolved[i] = True; i += 1
    if not ok and tl > 0.3: log.append('stop: float32 precision exhausted'); break
print('\n'.join(log[-12:]))
print(f'R{R}: knots solved {np.isfinite(N).sum()}; distinct values resolved {resolved.mean():.4f}, rows resolved {cnt[resolved].sum() / cnt.sum():.5f}; dt range {np.nanmin(dts):.0f}..{np.nanmax(dts):.0f}')
print('knots:', [int(x) if np.isfinite(x) else None for x in N])
np.savez(f'dt_map_r{R}.npz', N=N, z=z.astype(np.float32), dt=dts, cnt=cnt, resolved=resolved)
