"""Price block, step G: recover the per-regime quantile map from 'echo' transitions (the one-row-memory term relaxing: du = -b_t * w, w fixed vector over the 22 columns).
G(P) piecewise linear with knots at integers 0..99 (values q_k).  ALS over (q, w, b_t) with trimming.  usage: pxG.py REGIME NSEQ -> qt2/G_r{R}.npz"""
import numpy as np, sys, pyarrow.parquet as pq, collections, time
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
R = int(sys.argv[1]); NS = int(sys.argv[2]); np.set_printoptions(linewidth=250, precision=4, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); cols = list(range(22)) + list(range(52, 74))
SA = np.array([1, -1, -1, 1, -1, 1, -1, 1, 1, -1, 1]); SE = np.array([-1, -1, -1, -1, -1, -1, 1, 1, -1, -1, 1])
rs = np.random.RandomState(1); seqs = np.flatnonzero(rv == R); seqs = seqs[rs.permutation(len(seqs))[:NS]]; PB = []; PA = []; combo = collections.Counter(); t0 = time.time()
for s in seqs:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols]).astype(np.float64); P = ndtr(z) * 99
    for k in (0, 22):
        p = P[:, k:k + 22]; d = np.sign(p[1:] - p[:-1]); sb = d[:, :11] @ SA; sa = d[:, 11:] @ SE; ok = (np.abs(sb) == 11) & (np.abs(sa) == 11)
        for x, y in zip(sb[ok], sa[ok]): combo[(int(x > 0), int(y > 0))] += 1
        PB.append(p[:-1][ok]); PA.append(p[1:][ok])
PB = np.concatenate(PB); PA = np.concatenate(PA); print(f'r{R}: {len(seqs)} seqs, echo-pattern transitions {len(PB)}, sign combos (bid+a, ask+e): {dict(combo)}, load {time.time() - t0:.0f}s', flush=True)
def design(P):          # rows -> (idx0, w0, idx1, w1): G(P) = w0*q[i0] + w1*q[i1]
    k = np.clip(np.floor(P), 0, 98).astype(int); f = P - k; return k, 1 - f, k + 1, f
kb, wb0, kb1, wb1 = design(PB); ka, wa0, ka1, wa1 = design(PA); N = len(PB)
def Gof(q, k, w0, k1, w1): return q[k] * w0 + q[k1] * w1
q = np.arange(100.0); keep = np.ones(N, bool)
for it in range(36):
    dU = Gof(q, ka, wa0, ka1, wa1) - Gof(q, kb, wb0, kb1, wb1)                       # (N,22)
    # rank-1 fit on kept rows
    Uk = dU[keep]; w = np.linalg.svd(Uk[rs.permutation(len(Uk))[:20000]], full_matrices=False)[2][0]; w /= np.linalg.norm(w); b = dU @ w
    res = dU - b[:, None] * w[None]; rel = np.sqrt((res ** 2).sum(1) / np.maximum((dU ** 2).sum(1), 1e-30))
    if it % 5 == 0 or it == 35: print(f'it {it:2d}: kept {keep.mean():.3f} | relative residual quantiles 50/90/99% (kept): {np.quantile(rel[keep], [.5, .9, .99])} | all: {np.quantile(rel, [.5, .9])}', flush=True)
    if it >= 10: keep = rel < max(np.quantile(rel, .7), 1e-4) if it < 30 else rel < max(3 * np.quantile(rel[keep], .5), 1e-5)
    # solve q given b, w (normalise b to unit rms so the scale of q is fixed), offset fixed by a soft anchor
    bn = b / np.sqrt((b[keep] ** 2).mean()); idx = np.flatnonzero(keep); 
    if len(idx) > 60000: idx = idx[rs.permutation(len(idx))[:60000]]
    M = np.zeros((100, 100)); rhs = np.zeros(100)
    for j in range(22):
        A = np.zeros((len(idx), 100)); r_ = np.arange(len(idx))
        np.add.at(A, (r_, ka[idx, j]), wa0[idx, j]); np.add.at(A, (r_, ka1[idx, j]), wa1[idx, j]); np.add.at(A, (r_, kb[idx, j]), -wb0[idx, j]); np.add.at(A, (r_, kb1[idx, j]), -wb1[idx, j])
        M += A.T @ A; rhs += A.T @ (bn[idx] * w[j])
    cov = np.diag(M).copy(); Lap = np.zeros((100, 100))
    for k in range(99): Lap[k, k] += 1; Lap[k + 1, k + 1] += 1; Lap[k, k + 1] -= 1; Lap[k + 1, k] -= 1
    q = np.linalg.solve(M + 1e-9 * np.trace(M) / 100 * Lap + 1e-12 * np.trace(M) * np.ones((100, 100)), rhs)

# ---- exact stage: integer multiples k_t of the base echo, joint linear solve for (q, w) with w[9] fixed
def solve(idx, kt):
    n = len(idx); M = np.zeros((122, 122)); rhs = np.zeros(122); r_ = np.arange(n)
    for j in range(22):
        A = np.zeros((n, 122)); np.add.at(A, (r_, ka[idx, j]), wa0[idx, j]); np.add.at(A, (r_, ka1[idx, j]), wa1[idx, j]); np.add.at(A, (r_, kb[idx, j]), -wb0[idx, j]); np.add.at(A, (r_, kb1[idx, j]), -wb1[idx, j])
        if j == 9: y = kt.copy()
        else: A[:, 100 + j] = -kt; y = np.zeros(n)
        M += A.T @ A; rhs += A.T @ y
    cov = np.diag(M)[:100].copy(); reg = np.zeros((122, 122)); reg[:100, :100] = 1e-10 * cov.max() * Lap; reg[50, 50] += 1e-6 * cov.max(); M[109, 109] += 1.0
    x = np.linalg.solve(M + reg, rhs); wv = x[100:].copy(); wv[9] = 1.0; return x[:100], wv, cov
sc = w[9] * np.sqrt((b[keep] ** 2).mean()); q = q / sc; w = w / w[9]          # rescale so that w[9] = 1 and dU = k * w
for it in range(8):
    dU = Gof(q, ka, wa0, ka1, wa1) - Gof(q, kb, wb0, kb1, wb1); kt_all = dU @ w / (w @ w); beta = np.median(np.abs(kt_all[keep])) if it == 0 else 1.0
    if it == 0: q = q / beta; dU = dU / beta; kt_all = kt_all / beta
    ki = np.round(kt_all); res = np.sqrt(((dU - ki[:, None] * w[None]) ** 2).sum(1) / (w @ w)); inl = (ki != 0) & (res < (0.05 if it < 2 else 0.01 if it < 5 else 0.002) * 1.0)
    print(f'exact it {it}: inliers {inl.mean():.3f} | residual/|w| quantiles over inliers 50/90/99%: {np.quantile(res[inl], [.5, .9, .99])} | |k| counts {dict(zip(*np.unique(np.abs(ki[inl]).astype(int), return_counts=True)))}', flush=True)
    idx = np.flatnonzero(inl); idx = idx[rs.permutation(len(idx))[:80000]]; q, w, cov = solve(idx, ki[idx])
dU = Gof(q, ka, wa0, ka1, wa1) - Gof(q, kb, wb0, kb1, wb1); kt_all = dU @ w / (w @ w); ki = np.round(kt_all); res = np.sqrt(((dU - ki[:, None] * w[None]) ** 2).sum(1) / (w @ w))
print('FINAL: share of echo-pattern transitions with residual < 1e-3 / 1e-2 / 5e-2:', [(res < t).mean().round(4) for t in (1e-3, 1e-2, 5e-2)], '| per-column abs error over those <1e-2 (quantile 99%):', float(np.quantile(np.abs(dU - ki[:, None] * w[None])[res < 1e-2], .99)))
np.savez(f'/workspace/cx/qt2/G_r{R}.npz', q=q, w=w, cov=cov)
dq = np.diff(q); print('knots visited:', (cov > 1e-9 * cov.max()).sum(), '| dq < -1e-3:', (dq < -1e-3).sum(), '| dq ~ 0 (plateaus, <1e-3):', (np.abs(dq) < 1e-3).sum(), '| dq max:', dq.max())
print('w bid:', w[:11], '\nw ask:', w[11:], '\n|w|^2 bid, ask:', (w[:11] ** 2).sum(), (w[11:] ** 2).sum())
np.savez(f'/workspace/cx/qt2/G_r{R}.npz', q=q, w=w, cov=cov)
