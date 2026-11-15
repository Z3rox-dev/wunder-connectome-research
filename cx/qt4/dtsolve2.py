"""a0 decode v2.  Model: p = Phi(z)*99 = k + (log dt - q_k)/(q_{k+1} - q_k) inside bin k, q_k = log N_k, dt positive integer.
Bin walk with integer search for the first interior value; integrality checked with a tolerance derived from float32 precision of z.
Atoms at integer / half-integer p with no interior values before them = tie blocks lo..hi (value = next integer).  usage: dtsolve2.py R"""
import numpy as np, sys
from scipy.special import ndtr
from scipy.stats import norm
R = int(sys.argv[1]); d = np.load(f'ext_vals_r{R}.npz'); z = d['v0'].astype(np.float64); cnt = d['c0']; p = ndtr(z) * 99; n = len(p)
dp = 99 * norm.pdf(z) * np.maximum(np.abs(z), 1e-3) * 2.0 ** -23 * 2      # ~ 2 ulp of float32 z, in p units
EPS = 3e-5; isat = np.abs(p * 2 - np.round(p * 2)) < 2 * EPS
dts = np.full(n, np.nan); res = np.full(n, np.nan); N = np.full(100, np.nan)
i = 0
if p[0] < 1e-4:          # clipped minimum: dt <= N_0; take the value of the next interior structure to fix N_0 (search below)
    i = 1
k = 0; N0c = None
def solve_bin(qk, k, I, nxt_atom):
    """return (c, s, score) best integer for first interior value."""
    best = None; Nk = np.exp(qk); Nk = round(Nk) if abs(Nk - round(Nk)) < 1e-3 else Nk; base = int(np.floor(Nk + 1e-9)) + 1 if Nk != int(Nk) else int(Nk) + 1
    for c in range(base, base + 5000000):
        lc = np.log(c); s = (lc - qk) / (p[I[0]] - k)
        if s <= 0: continue
        dt = np.exp(qk + (p[I] - k) * s); tol = np.maximum(0.02, dt * s * dp[I] * 3)
        bad = np.abs(dt - np.round(dt)) > tol
        Nn = np.exp(qk + s)
        if nxt_atom and abs(Nn - round(Nn)) > max(0.02, Nn * s * 3e-5): bad = np.r_[bad, True]
        if not bad.any(): return c, s
        if dt[-1] * s * dp[I[-1]] > 0.5 and len(I) > 1 and c > base + 50: return None   # unresolvable regime
    return None
qk = None
# N_0: try small integers; the one whose first bins solve with the most interior values integer wins
def run(N0):
    N = np.full(100, np.nan); N[0] = N0; dts = np.full(n, np.nan); res = np.full(n, np.nan); k = 0; i = 1 if p[0] < 1e-4 else 0
    if i == 1: dts[0] = N0
    while i < n and k < 99:
        qk = np.log(N[k]); j = i
        while j < n and p[j] < k + 1 - EPS: j += 1
        I = np.arange(i, j)
        if len(I) == 0:
            m = p[j]; lo = k + 1; hi = int(round(2 * m - lo))
            if hi < lo or hi > 99: return N, dts, res, f'tie error k={k} m={m:.5f}'
            v = np.floor(N[k] + 1e-6) + 1; N[lo:hi + 1] = v; dts[j] = v; res[j] = 0; k = hi; i = j + 1; continue
        nxt_atom = j < n and abs(p[j] - (k + 1)) < EPS
        sol = solve_bin(qk, k, I, nxt_atom)
        if sol is None:
            # fall back: least squares on log-lattice impossible -> stop
            return N, dts, res, f'unresolved from bin {k} (interior {len(I)}, dt~{np.exp(qk):.0f})'
        c, s = sol; dt = np.exp(qk + (p[I] - k) * s); dts[I] = dt; res[I] = dt - np.round(dt); Nn = np.exp(qk + s); N[k + 1] = round(Nn) if abs(Nn - round(Nn)) < 1e-3 * max(1, Nn * s * 1e-2) else Nn; k += 1; i = j
        if nxt_atom:
            # atom on knot k (could start a tie block: check following atoms with nothing between)
            dts[j] = N[k]; res[j] = N[k] - round(N[k]); i = j + 1
    return N, dts, res, 'ok'
out = []
for N0 in range(1, 12):
    N, dts_, res_, msg = run(float(N0)); good = np.isfinite(dts_)
    sc = (np.isfinite(N).sum(), good.sum()); out.append((sc, N0, N, dts_, res_, msg)); print(f'N0={N0}: knots {sc[0]}, decoded values {sc[1]}/{n}, {msg}', flush=True)
out.sort(key=lambda x: x[0], reverse=True); sc, N0, N, dts, res, msg = out[0]
good = np.isfinite(dts); w = cnt[good]
print(f'R{R} best N0={N0}: knots solved {sc[0]}; decoded distinct {good.mean():.4f} (rows {w.sum() / cnt.sum():.4f}); max |dt - int| {np.nanmax(np.abs(res)):.3g}; dt range {np.nanmin(dts):.0f}..{np.nanmax(dts):.0f}')
print('knots N_k (first 40):', [round(x, 2) for x in N[:40]])
print('knots N_k (last 20):', [round(x, 1) for x in N[80:]])
np.savez(f'dt_map_r{R}.npz', N=N, z=z.astype(np.float32), dt=dts, cnt=cnt)
