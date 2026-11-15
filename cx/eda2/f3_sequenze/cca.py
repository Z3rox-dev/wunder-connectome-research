"""i0 <-> i1 coupling without decoding the mixed price columns: CCA between 100-row window sums of the i0 price-block changes (22)
and the i1 price-block changes (22), pooled per group, fit on half the sequences, canonical correlation measured on the other half.
Contemporaneous (i0[t] ~ i1[t]), i1 leads (i1[t] ~ i0[t+1]), i0 leads (i0[t] ~ i1[t+1]); also i0 own persistence (i0[t] ~ i0[t+1])."""
import numpy as np
from sklearn.cross_decomposition import CCA
O = '/workspace/cx/eda2/f3_sequenze/'
Wn = np.load(O + 'win.npy').astype(np.float32); g = np.load(O + 'grp.npz'); grp, sp = g['grp'], g['sp']
GN = ['t.125', 't.241', 't.469', 'big c0', 'big c1', 'big c2']
rng = np.random.default_rng(0)
def cc(A, B, ids_tr, ids_te):
    a_tr, b_tr = A[ids_tr].reshape(-1, A.shape[-1]), B[ids_tr].reshape(-1, B.shape[-1]); a_te, b_te = A[ids_te].reshape(-1, A.shape[-1]), B[ids_te].reshape(-1, B.shape[-1])
    qa = np.nanquantile(a_tr, [.005, .995], axis=0); qb = np.nanquantile(b_tr, [.005, .995], axis=0)
    fix = lambda M, q: np.clip(np.nan_to_num(M, posinf=0, neginf=0), q[0], q[1])
    a_tr, a_te, b_tr, b_te = fix(a_tr, qa), fix(a_te, qa), fix(b_tr, qb), fix(b_te, qb)
    mu_a, sd_a, mu_b, sd_b = a_tr.mean(0), a_tr.std(0) + 1e-6, b_tr.mean(0), b_tr.std(0) + 1e-6
    A_, B_ = (a_tr - mu_a) / sd_a, (b_tr - mu_b) / sd_b; n = len(A_)
    Saa, Sbb, Sab = A_.T @ A_ / n + 1e-3 * np.eye(A_.shape[1]), B_.T @ B_ / n + 1e-3 * np.eye(B_.shape[1]), A_.T @ B_ / n
    Wa = np.linalg.inv(np.linalg.cholesky(Saa)).T; Wb = np.linalg.inv(np.linalg.cholesky(Sbb)).T
    uu, ss, vt = np.linalg.svd(Wa.T @ Sab @ Wb); ca, cb = Wa @ uu[:, :2], Wb @ vt[:2].T
    u, v = ((a_te - mu_a) / sd_a) @ ca, ((b_te - mu_b) / sd_b) @ cb
    return [abs(np.corrcoef(u[:, k], v[:, k])[0, 1]) for k in range(2)]
print(f'{"group":8s} {"period":6s} {"i0~i1 same":>12s} {"i1 leads":>10s} {"i0 leads":>10s} {"i0~i0 next":>11s}   (test canonical corr 1st/2nd)')
for gi in range(6):
    for per, pm in (('train', sp == 0), ('valid', sp == 1)):
        ids = np.flatnonzero((grp == gi) & pm); ids = rng.permutation(ids)[:1500]; h = len(ids) // 2; tr, te = ids[:h], ids[h:]
        i0, i1 = Wn[:, :, :22], Wn[:, :, 22:]
        same = cc(i0, i1, tr, te); lead1 = cc(i1[:, :-1], i0[:, 1:], tr, te); lead0 = cc(i0[:, :-1], i1[:, 1:], tr, te); own = cc(i0[:, :-1], i0[:, 1:], tr, te)
        print(f'{GN[gi]:8s} {per:6s} {same[0]:6.3f}/{same[1]:.3f} {lead1[0]:6.3f}/{lead1[1]:.2f} {lead0[0]:6.3f}/{lead0[1]:.2f} {own[0]:6.3f}/{own[1]:.2f}  n={len(ids)}', flush=True)
