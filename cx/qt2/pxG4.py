"""Price block, step G3: joint monotone fit of the per-regime maps with ONE echo vector w shared by all regimes.
Unknowns: dq_r >= 0 (99 per regime, G(P) = sum_k dq_k * clip(P-k,0,1)), w (22, w[9] = 1).  Echo transition t: G(Pa_j) - G(Pb_j) = k_t * w_j, k_t integer signed by the move of column 9.
usage: pxG3.py NSEQ  -> qt2/G3.npz (dq (4,99), w)"""
import numpy as np, sys, pyarrow.parquet as pq, time
from scipy.special import ndtr
from scipy.optimize import lsq_linear
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
NS = int(sys.argv[1]); np.set_printoptions(linewidth=250, precision=4, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); cols = list(range(22)) + list(range(52, 74))
SA = np.array([1, -1, -1, 1, -1, 1, -1, 1, 1, -1, 1]); SE = np.array([-1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1]); KK = np.arange(99.0)[None]
def load(R, ns, seed=1):
    rs = np.random.RandomState(seed); seqs = np.flatnonzero(rv == R); seqs = seqs[rs.permutation(len(seqs))[:ns]]; PB = []; PA = []
    for s in seqs:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols]).astype(np.float64); P = ndtr(z) * 99
        for k in (0, 22):
            p = P[:, k:k + 22]; d = np.sign(p[1:] - p[:-1]); ok = (np.abs(d[:, :11] @ SA) == 11) & (np.abs(d[:, 11:] @ SE) == 11) & (p[1:].min(1) >= 1 - 1e-9) & (p[1:].max(1) <= 98 + 1e-9) & (p[:-1].min(1) >= 1 - 1e-9) & (p[:-1].max(1) <= 98 + 1e-9)
            PB.append(p[:-1][ok]); PA.append(p[1:][ok])
    return np.concatenate(PB), np.concatenate(PA)
def Gq(dq, P): return np.interp(P, np.arange(100.0), np.concatenate([[0], np.cumsum(dq)]))
def F(Pb, Pa, j): return np.clip(Pa[:, j, None] - KK, 0, 1) - np.clip(Pb[:, j, None] - KK, 0, 1)
D = {}; t0 = time.time()
for R in range(4):
    Pb, Pa = load(R, NS); g = np.load(f'/workspace/cx/qt2/G_r{R}.npz'); q = g['q']; w0 = g['w']
    if np.diff(q).sum() < 0: q = -q
    dq = np.clip(np.diff(q), 0, None); D[R] = dict(Pb=Pb, Pa=Pa, dq=dq, w0=w0); print(f'r{R}: echo-pattern transitions {len(Pb)} ({time.time() - t0:.0f}s)', flush=True)
w = D[1]['w0'].copy(); w[19] = D[0]['w0'][19]
def classify(R, w, thr):
    d = D[R]; dU = Gq(d['dq'], d['Pa']) - Gq(d['dq'], d['Pb']); k = np.round(dU @ w / (w @ w)); res = np.sqrt(((dU - k[:, None] * w[None]) ** 2).sum(1) / (w @ w)); sg = np.sign(d['Pa'][:, 9] - d['Pb'][:, 9])
    inl = (k != 0) & (res < thr) & (np.sign(k) == sg); return k, res, inl
def solve(regs, w_fixed=None, nmax=120000, seed=0):
    nr = len(regs); n = 99 * nr + 22; M = np.zeros((n, n)); rhs = np.zeros(n); rs = np.random.RandomState(seed)
    for a, R in enumerate(regs):
        d = D[R]; idx = np.flatnonzero(d['inl']); idx = idx[rs.permutation(len(idx))[:nmax]]; Pb = d['Pb'][idx]; Pa = d['Pa'][idx]; k = d['k'][idx]; sl = slice(99 * a, 99 * a + 99)
        for j in range(22):
            Fj = F(Pb, Pa, j); M[sl, sl] += Fj.T @ Fj
            if j == 9 or w_fixed is not None: rhs[sl] += Fj.T @ (k * (1.0 if j == 9 else w_fixed[j]))
            else: v = Fj.T @ k; M[sl, 99 * nr + j] -= v; M[99 * nr + j, sl] -= v; M[99 * nr + j, 99 * nr + j] += k @ k
    if w_fixed is not None: M[99 * nr:, 99 * nr:] = np.eye(22)
    else: M[99 * nr + 9, 99 * nr + 9] = 1.0
    M[np.arange(n), np.arange(n)] += 1e-12 * np.trace(M) / n; L = np.linalg.cholesky(M).T; y = np.linalg.solve(L.T, rhs)
    lb = np.concatenate([np.zeros(99 * nr), -np.inf * np.ones(22)]); r = lsq_linear(L, y, bounds=(lb, np.inf), method='trf', tol=1e-14, max_iter=400)
    x = r.x; wv = None if w_fixed is not None else x[99 * nr:].copy()
    if wv is not None: wv[9] = 1.0
    return [x[99 * a:99 * a + 99] for a in range(nr)], wv
def report(R, tag):
    d = D[R]
    if d['inl'].sum() == 0: print(f'  {tag} r{R}: NO inliers of', len(d['inl'])); return
    print(f'  {tag} r{R}: inliers {d["inl"].mean():.3f} of {len(d["inl"])} | residual quantiles 50/90/99% over inliers {np.quantile(d["res"][d["inl"]], [.5, .9, .99])} | |k| counts {dict(zip(*np.unique(np.abs(d["k"][d["inl"]]).astype(int), return_counts=True)))} | plateaus {(d["dq"] < 1e-6).sum()}', flush=True)
# stage A: r0 alone (rich, fits 100%), free w
w = D[0]['w0'].copy()
if np.diff(np.load('/workspace/cx/qt2/G_r0.npz')['q']).sum() < 0: pass
for it, thr in enumerate((.05, .02, .005, .002, .001, .001)):
    D[0]['k'], D[0]['res'], D[0]['inl'] = classify(0, w, thr); report(0, f'A{it}')
    (D[0]['dq'],), w = solve((0,), seed=it)
D[0]['k'], D[0]['res'], D[0]['inl'] = classify(0, w, .001); report(0, 'A-final'); print('   w bid', w[:11], '\n   w ask', w[11:], '\n   |w|^2 bid/ask', (w[:11] ** 2).sum(), (w[11:] ** 2).sum(), flush=True)
# stage B: other regimes with w fixed; start from |k| = 1 for every transition, then reclassify with a tightening threshold
for R in (1, 2, 3):
    d = D[R]; sg = np.sign(d['Pa'][:, 9] - d['Pb'][:, 9]); d['k'] = sg.copy(); d['inl'] = sg != 0; d['res'] = np.zeros(len(sg))
    for it, thr in enumerate((None, .45, .3, .2, .1, .05, .02, .005, .002, .001, .001)):
        if thr is not None: d['k'], d['res'], d['inl'] = classify(R, w, thr); report(R, f'B{it}')
        (d['dq'],), _ = solve((R,), w_fixed=w, seed=it)
    d['k'], d['res'], d['inl'] = classify(R, w, .001); report(R, 'B-final')
np.savez('/workspace/cx/qt2/G3.npz', dq=np.stack([D[R]['dq'] for R in range(4)]), w=w); print('saved')
for R in range(4): print(f'r{R} dq:', D[R]['dq'].round(4))
