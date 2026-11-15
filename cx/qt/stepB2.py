"""Step B2: recover the orthogonal mixing matrix A (11 x 11) of one volume block: du = A dn * unit, dn integer, A orthogonal (verified on r3: single-source directions are orthonormal).
Greedy selection of mutually orthogonal exact directions (pooled over regimes), completion + L1 polishing on the rotation group, integrality report per regime.
Usage: python stepB2.py BLK NSEQ   -> qt/A_b{BLK}.npy"""
import numpy as np, sys, pyarrow.parquet as pq, torch
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=250, precision=3, suppress=True)
BLKS = [int(v) for v in sys.argv[1].split(',')]; BLK = sys.argv[1].replace(',', '_'); NSEQ = int(sys.argv[2]); BL = ((22, 33), (33, 44), (74, 85), (85, 96))
Lr = np.load('/workspace/cx/qt/Lreg.npy'); U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); rs = np.random.RandomState(1); DU = []
VX = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r')
for r in range(4):
    sl = np.exp(Lr[r]); idx = np.sort(np.flatnonzero(rv == r)[rs.permutation((rv == r).sum())[:NSEQ]]); D = []
    for s in idx:
      for bk in BLKS:
        a, b = BL[bk]; pxa, pxb = (0, 22) if a < 52 else (52, 74)
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(a, b)]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(a, b)]).astype(np.float64)
        P = ndtr(z) * 99.0; B = np.clip(np.floor(P), 0, 98).astype(int); dP = P[1:] - P[:-1]; x16 = np.asarray(VX[s, :, pxa:pxb]); pxs = (x16[1:] == x16[:-1]).all(1)
        ev = (B[1:] == B[:-1]).all(1) & (dP != 0).any(1) & ((B[1:] >= 1) & (B[1:] <= 97)).all(1) & pxs
        D.append(dP[ev] * sl[B[1:][ev]])
    DU.append(np.concatenate(D)); dn_ = DU[-1] / np.linalg.norm(DU[-1], axis=1, keepdims=True); print('regime', r, 'px-unchanged in-bin events', len(DU[-1]), '| eigenvalues of the direction covariance:', np.round(np.sort(np.linalg.eigvalsh(dn_.T @ dn_ / len(dn_)))[::-1], 4), flush=True)
cand = []
for r in range(4):
    d = DU[r]; n = len(d); nrm = np.linalg.norm(d, axis=1); u = d / nrm[:, None]; am = np.argmax(np.abs(u), 1); u = u * np.sign(u[np.arange(n), am])[:, None]
    key = np.round(u / 1e-4).astype(np.int64); _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); o = np.argsort(cnt)[::-1][:400]
    for k in o:
        if cnt[k] < 8: break
        cand.append((cnt[k] / n, r, u[inv == k].mean(0)))
# merge near-identical candidates across grid cells / regimes
cand.sort(key=lambda x: -x[0]); dirs = []; wts = []
for w, r, v in cand:
    v = v / np.linalg.norm(v)
    for i, e in enumerate(dirs):
        if abs(v @ e) > 1 - 1e-6: wts[i] += w; break
    else: dirs.append(v); wts.append(w)
o = np.argsort(wts)[::-1]; dirs = [dirs[i] for i in o]; wts = [wts[i] for i in o]; print('distinct exact directions (pooled):', len(dirs), 'top weights', np.round(wts[:14], 3))
basis = []
for v, w in zip(dirs, wts):
    if all(abs(v @ e) < 2e-3 for e in basis): basis.append(v); print('  accept w %.4f' % w, np.round(v, 3))
    if len(basis) == 11: break
print('greedy orthogonal basis size', len(basis))
Bm = np.array(basis).T
if Bm.shape[1] < 11:        # complete with an orthonormal basis of the complement
    q, _ = np.linalg.qr(np.c_[Bm, np.random.RandomState(0).randn(11, 11 - Bm.shape[1])]); Bm = np.c_[Bm, q[:, Bm.shape[1]:]]
# L1 polishing on the rotation group (all regimes, equal weight), starting from the greedy basis
Xs = [torch.tensor(d / np.linalg.norm(d, axis=1, keepdims=True)) for d in DU]; best = None
def fit(R0, iters, lr, seed):
    torch.manual_seed(seed); S = torch.zeros(11, 11, dtype=torch.float64, requires_grad=True); opt = torch.optim.Adam([S], lr); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters, lr * 0.02)
    for it in range(iters):
        Q = R0 @ torch.matrix_exp(S - S.T); l = sum((x[torch.randint(0, len(x), (20000,))] @ Q).abs().sum(1).mean() for x in Xs) / 4; opt.zero_grad(); l.backward(); opt.step(); sch.step()
    with torch.no_grad(): Q = R0 @ torch.matrix_exp(S - S.T); l = sum((x @ Q).abs().sum(1).mean() for x in Xs) / 4
    return l.item(), Q.numpy()
nb = len(basis)
import os
for bk in BLKS:           # candidates from the single-block fits
    f_ = f'/workspace/cx/qt/A_b{bk}.npy'
    if len(BLKS) > 1 and os.path.exists(f_):
        l, Q = fit(torch.tensor(np.load(f_)), 1500, 3e-3, 100 + bk); print('  init from block', bk, 'fit: final L1 %.5f' % l, flush=True)
        if best is None or l < best[0]: best = (l, Q)
for seed in range(6):
    q, _ = np.linalg.qr(np.c_[np.array(basis).T, np.random.RandomState(seed).randn(11, 11 - nb)]) if nb < 11 else (np.array(basis).T, None)
    q[:, :nb] = np.array(basis).T; l, Q = fit(torch.tensor(q), 2500, 2e-2, seed); print('  restart', seed, 'final L1 %.5f' % l, flush=True)
    if best is None or l < best[0]: best = (l, Q)
A = best[1]; Bm = np.array(basis).T; print('orthogonality error', np.abs(A.T @ A - np.eye(11)).max(), '| greedy directions recovered (|cos| with best column):', np.round(np.abs(A.T @ Bm).max(0), 4))
np.save(f'/workspace/cx/qt/A_b{BLK}.npy', A)
for r in range(4):
    s = DU[r] @ A; act = np.abs(s) > 1e-6 * np.abs(s).max(1, keepdims=True); nact = (np.abs(s) > 1e-4 * np.abs(s).max(1, keepdims=True)).sum(1)
    units = []
    for k in range(11):
        v = np.abs(s[:, k]); v = v[v > 1e-4 * np.abs(s).max(1)]
        if len(v) < 50: units.append(np.nan); continue
        q = np.round(np.log(v) / 2e-4).astype(np.int64); vals, c = np.unique(q, return_counts=True); modes = np.exp(vals[np.argsort(c)[::-1][:6]] * 2e-4); base = modes.min()
        # refine base as the largest value g such that the main modes are integer multiples
        for div in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10):
            g = modes[0] / div
            if np.all(np.abs(modes / g - np.round(modes / g)) < 2e-2): base = g
        units.append(base)
    units = np.array(units); frac = [np.mean(np.abs(s[:, k] / units[k] - np.round(s[:, k] / units[k])) < 0.02) if np.isfinite(units[k]) else np.nan for k in range(11)]
    print(f'regime {r}: number of active sources per event: 1: {np.mean(nact == 1):.3f} 2: {np.mean(nact == 2):.3f} 3+: {np.mean(nact >= 3):.3f} | activity share per source', np.round(act.mean(0), 3))
    print('     base unit per source', np.round(units, 4), '| share of increments within 0.02 of an integer multiple', np.round(frac, 3))
