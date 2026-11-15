"""Solve the a0 quantile map per regime: a0 = Phi^-1(QT_r(log dt)/99*...) with dt a positive integer; knots q_k = log N_k.
Walk the sorted distinct p values bin by bin; in each bin find the integer dt of the first interior value (search) such that all interior values decode to integers and N_{k+1} is (near) integer.
Ties: an atom at p = m with no interior values from the previous knot is a tie block lo..hi with (lo+hi)/2 = m.  Output: knots N[0..99] (float), decoded dt per distinct value, integrality report."""
import numpy as np, sys
from scipy.special import ndtr
R = int(sys.argv[1]); TOL = 0.02
d = np.load(f'ext_vals_r{R}.npz'); z = d['v0'].astype(np.float64); cnt = d['c0']; p = ndtr(z) * 99
atom_eps = 2e-5
isatom = np.abs(p * 2 - np.round(p * 2)) < atom_eps * 2
N = np.full(100, np.nan); k = 0; i = 0; n = len(p)
# knot 0: the smallest value; if it is the clipped atom (p ~ 0) it IS N_0
if p[0] < 1e-3: N[0] = None; start = 1
else: start = 0
log = []
# we do not know N_0 a priori: try candidates for N_0 and the first interior values jointly (small integers 1..20)
def decode_from(N0, verbose=False):
    N = np.full(100, np.nan); N[0] = N0; k = 0; i = start; dts = np.full(n, np.nan)
    if start == 1: dts[0] = N0
    while i < n and k < 99:
        # values in (k, k+1): interior
        j = i
        while j < n and p[j] < k + 1 - atom_eps: j += 1
        I = np.arange(i, j); qk = np.log(N[k])
        if len(I) == 0:
            # next value is at or beyond knot k+1: tie block
            m = p[j]; lo = k + 1; hi = int(round(2 * m - lo))
            if hi < lo: return None, None, f'bad tie at k={k} p={m}'
            # integer value of the atom: next integer above N[k] (assume no gap)  -> refined by the next interior bin if wrong
            val = np.floor(N[k] + 1e-9) + 1
            N[lo:hi + 1] = val; dts[j] = val; k = hi; i = j + 1; continue
        found = None
        base = int(np.floor(N[k] + 1e-9)) + 1
        for c in range(base, base + 200000):
            sl = (np.log(c) - qk) / (p[I[0]] - k); qn = qk + sl
            if len(I) > 1:
                dt = np.exp(qk + (p[I] - k) * sl)
                if np.max(np.abs(dt - np.round(dt))) > TOL: continue
            Nn = np.exp(qn)
            if abs(Nn - round(Nn)) > TOL and (j >= n or abs(p[j] - (k + 1)) > atom_eps): pass   # knot may be non-integer if no atom sits on it
            elif abs(Nn - round(Nn)) > TOL: continue
            found = (c, sl); break
        if found is None: return None, None, f'no solution in bin {k} (interior {len(I)})'
        c, sl = found; dts[I] = np.exp(qk + (p[I] - k) * sl); N[k + 1] = np.exp(qk + sl); k += 1; i = j
        if i < n and abs(p[i] - k) < atom_eps:
            # atom exactly on knot k (single knot, not a tie block, since interior values preceded)
            m = p[i]; dts[i] = N[k]; i += 1
            # tie block continuing? (atom at half/integer > k with nothing between)
    return N, dts, 'ok'
best = None
for N0 in range(1, 30):
    Nk, dts, msg = decode_from(float(N0))
    if Nk is None: continue
    good = np.isfinite(dts); frac = np.mean(np.abs(dts[good] - np.round(dts[good])) < TOL); cov = good.mean()
    print(f'N0={N0}: coverage {cov:.4f}, integer share {frac:.5f}, knots solved {np.isfinite(Nk).sum()}', msg)
    if best is None or (cov, frac) > best[0]: best = ((cov, frac), N0, Nk, dts)
(cov, frac), N0, Nk, dts = best
print('best N0', N0, 'knots N_k:', np.round(Nk, 3).tolist())
np.savez(f'dt_map_r{R}.npz', N=Nk, z=z.astype(np.float32), dt=dts)
w = cnt[np.isfinite(dts)]; e = np.abs(dts - np.round(dts))[np.isfinite(dts)]
print(f'row-weighted share integer within .02: {np.sum(w * (e < .02)) / w.sum():.6f}; within .1 {np.sum(w * (e < .1)) / w.sum():.6f}; max dt {np.nanmax(dts):.1f}')
