"""a0 decode v3 (all knots N_k are INTEGER sample values: sklearn QuantileTransformer, subsample 10000 -> quantile positions 101*k exact).
p = Phi(z)*99 in bin k:  log dt = log N_k + (p-k) * (log N_{k+1} - log N_k),  dt, N_k positive integers.
For each bin: vectorised search of integer N_{k+1} (N_k < N_{k+1} <= cap) such that every interior value decodes to an integer (tolerance from float32 precision);
the smallest passing candidate is taken, ambiguity (several passing) is reported.  Ties: atom at half-integer / integer m after an empty stretch = knots lo..hi equal."""
import numpy as np, sys
from scipy.special import ndtr
from scipy.stats import norm
R = int(sys.argv[1]); d = np.load(f'ext_vals_r{R}.npz'); z = d['v0'].astype(np.float64); cnt = d['c0']; p = ndtr(z) * 99; n = len(p)
ulp = np.spacing(np.abs(z).astype(np.float32)).astype(np.float64); dp = 99 * norm.pdf(z) * ulp      # 1 ulp of float32 z in p units
EPS = 3e-5
def bin_search(Nk, k, I, cap):
    f = p[I] - k; lNk = np.log(Nk); cands = np.arange(Nk + 1, cap + 1, dtype=np.float64); ok = np.ones(len(cands), bool)
    order = np.argsort(-f)          # test the most informative (largest f) first
    for t in order:
        if not ok.any(): break
        c = cands[ok]; dt = np.exp(lNk + f[t] * (np.log(c) - lNk)); tol = np.maximum(1e-3, 2.5 * dt * (np.log(c) - lNk) * dp[I[t]])
        ok[np.flatnonzero(ok)[np.abs(dt - np.round(dt)) > tol]] = False
    pas = cands[ok]; return pas
def run(N0, verbose=False):
    N = np.full(100, np.nan); N[0] = N0; dts = np.full(n, np.nan); amb = []; k = 0; i = 0
    while i < n and p[i] < EPS: dts[i] = N0; i += 1
    while i < n and k < 99:
        j = i
        while j < n and p[j] < k + 1 - EPS: j += 1
        I = np.arange(i, j)
        if len(I) == 0:
            m = p[j]; lo = k + 1; hi = int(round(2 * m - lo))
            if abs(2 * m - round(2 * m)) > 2 * EPS or hi < lo or hi > 99: return N, dts, amb, f'tie error k={k} m={m:.6f}'
            N[lo:hi + 1] = N[k] + 1; dts[j] = N[k] + 1; amb.append((k, 'tie-assumed-next-int')); k = hi; i = j + 1; continue
        prev = np.log(N[k]) - np.log(N[k - 1]) if k > 0 and N[k - 1] > 0 else 2.0
        cap = int(min(N[k] * np.exp(max(prev, 0.05) * 8) + 50, N[k] + 3e6))
        pas = bin_search(N[k], k, I, cap)
        if len(pas) == 0: return N, dts, amb, f'no integer solution in bin {k} (interior {len(I)}, N_k {N[k]:.0f}, cap {cap})'
        Nn = pas[0]
        if len(pas) > 1: amb.append((k, len(pas), pas[:3].tolist()))
        dts[I] = np.exp(np.log(N[k]) + (p[I] - k) * (np.log(Nn) - np.log(N[k]))); N[k + 1] = Nn; k += 1; i = j
        if i < n and abs(p[i] - k) < EPS: dts[i] = N[k]; i += 1
    return N, dts, amb, 'ok'
res = []
for N0 in range(1, 15):
    N, dts, amb, msg = run(float(N0)); res.append((np.isfinite(N).sum(), -len(amb), N0, N, dts, amb, msg))
    print(f'N0={N0}: knots {np.isfinite(N).sum()}, ambiguous bins {len(amb)}, {msg}', flush=True)
res.sort(key=lambda x: (x[0], x[1]), reverse=True); nk, na, N0, N, dts, amb, msg = res[0]
good = np.isfinite(dts); e = np.abs(dts - np.round(dts))
print(f'R{R} best N0={N0}: knots {nk}, decoded {good.mean():.5f} of distinct values ({cnt[good].sum() / cnt.sum():.5f} of rows), max |dt-int| {np.nanmax(e):.3g}; {msg}')
print('ambiguities:', amb[:15])
print('knots:', N.astype(np.int64).tolist() if np.isfinite(N).all() else N.tolist())
np.savez(f'dt_map_r{R}.npz', N=N, z=z.astype(np.float32), dt=dts, cnt=cnt)
