"""Exact volume decode including the extreme bins (11-10, workspace-65).
(1) tail widths refitted from single-tail rows solved by integer snapping (weighted LS of |u - edge| on x); (2) decode_block(P, r, block): body columns from the map,
tail columns by snapping: enumerate integer values of k well-conditioned sources inside the uncertainty window, solve for the k tail u's, keep the solution with all 11 sources integer.
usage: python snapdec.py fit   -> runs/qtd_v4.pt ;  python snapdec.py eval R block"""
import numpy as np, sys, itertools, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U_ = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U_[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
KN = np.arange(100.0); BL = (22, 33, 74, 85)
def load_blk(R, B, seqs):
    out = []
    for s in seqs:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(BL[B], BL[B] + 11)]); out.append(ndtr(np.column_stack([t[n_].to_numpy() for n_ in t.column_names]).astype(np.float64)) * 99)
    return out
def perr(P):            # float32 rounding of the quantile p/99, in p units (x2 margin)
    return 2 * 99 * np.spacing((P / 99).astype(np.float32)).astype(np.float64)
def decode_block(P, q, A, tol=.02, maxcomb=200000, halfw=None):
    """P (T,11) p-coordinates of one block, q (100,) knot values incl. c0, A (11,11); halfw: optional (T,11) or (11,) half-width (lots) of the uncertainty of each mixed column u (e.g. one fp16 step on training data); default = float32 rounding of the quantile.  Returns n (T,11) integer-snapped where possible, ok (T,) bool, k (T,) number of tail columns."""
    u = np.interp(P, KN, q); n = u @ A; tl = (P < 1) | (P > 98); k = tl.sum(1); ok = np.zeros(len(P), bool)
    body = k == 0; nb = np.round(n[body]); ok[body] = np.abs(n[body] - nb).max(1) < tol; n[body] = nb
    w0 = q[1] - q[0]; w98 = q[99] - q[98]
    for i in np.flatnonzero(k > 0):
        J = np.flatnonzero(tl[i]); b = u[i] @ A - u[i, J] @ A[J]; AJ = A[J]                                  # n = b + u_J @ A_J
        err = (perr(P[i, J]) * np.where(P[i, J] < 1, w0, w98) + 2.0) if halfw is None else (np.asarray(halfw)[i, J] if np.ndim(halfw) == 2 else np.asarray(halfw)[J])
        # choose |J| sources with the best-conditioned A[J, K]
        Kset = []; rem = list(range(11))
        for _ in range(len(J)):
            best = max(rem, key=lambda c: abs(np.linalg.det(AJ[:, Kset + [c]][:len(Kset) + 1])) if len(Kset) + 1 <= len(J) else 0); Kset.append(best); rem.remove(best)
        AK = AJ[:, Kset]; ctr = b[Kset] + u[i, J] @ AK; rad = np.abs(AK).T @ err + 1
        grids = [np.arange(np.floor(c - r_), np.ceil(c + r_) + 1) for c, r_ in zip(ctr, rad)]
        if np.prod([len(g) for g in grids]) > maxcomb: continue
        M = np.array(list(itertools.product(*grids))); uJ = np.linalg.solve(AK.T, (M - b[Kset]).T).T          # (ncomb, |J|)
        N = b[None] + uJ @ AJ; e = np.abs(N - np.round(N)).max(1); j = e.argmin()
        if e[j] < tol and (e < tol).sum() == 1: n[i] = np.round(N[j]); ok[i] = True
        elif e[j] < tol: n[i] = np.round(N[j])
    return n, ok, k
if __name__ == '__main__':
    d = torch.load('/workspace/cx/runs/qtd_v3.pt', weights_only=False); L = d['L'].numpy().copy(); A = d['A'].numpy(); C0 = d['c0'].numpy()
    if sys.argv[1] == 'fit':
        Lnew = L.copy(); widths = {}; SEED = {(0, 0): 1654199., (0, 98): 1046075., (1, 0): 794455., (1, 98): 628212., (2, 0): 219966.7, (2, 98): 269829.}
        for R in (0, 1, 2):
            q = np.concatenate([[0], np.cumsum(np.exp(L[R]))]) + C0[R]
            for kn in (0, 98):
                X = []; Y = []
                for B in range(4):
                    for P in load_blk(R, B, np.flatnonzero(rv == R)[:25]):
                        tl = (P < 1) | (P > 98); one = np.flatnonzero(tl.sum(1) == 1)
                        for i in one[::4]:
                            j = int(tl[i].argmax())
                            if (P[i, j] < 1) != (kn == 0): continue
                            u = np.interp(P[i], KN, q); b = u @ A[B] - u[j] * A[B][j]; a = A[B][j]; edge = q[1] if kn == 0 else q[98]; x = (1 - P[i, j]) if kn == 0 else (P[i, j] - 98)
                            if x < 1e-6: continue
                            kk = int(np.abs(a).argmax()); ws = SEED[(R, kn)]; est = edge - ws * x if kn == 0 else edge + ws * x; W = 0.01 * ws * x + 50
                            lo_, hi_ = sorted([b[kk] + a[kk] * (est - W), b[kk] + a[kk] * (est + W)]); m = np.arange(np.floor(lo_), np.ceil(hi_) + 1)
                            uj = (m - b[kk]) / a[kk]; N = b[None] + uj[:, None] * a[None]; e = np.abs(N - np.round(N)).max(1); sol = uj[e < .02]
                            if len(sol) == 1: X.append(x); Y.append(abs(sol[0] - edge))
                X = np.array(X); Y = np.array(Y); assert len(X) > 50, ('too few rows', R, kn, len(X)); w = np.sum(X * Y) / np.sum(X * X); rel = np.abs(Y - w * X) / np.maximum(Y, 1)
                widths[(R, kn)] = w; print(f'r{R} bin{kn}: rows {len(X)}, width {w:.2f} (old {q[1] - q[0] if kn == 0 else q[99] - q[98]:.2f}); relative residual median {np.median(rel):.2e}', flush=True)
                Lnew[R, 0 if kn == 0 else 98] = np.log(w)
        out = dict(d); out.update(L=torch.tensor(Lnew), note=d['note'] + ' | v4: tail widths of r0/r1/r2 refitted by integer snapping (qt4/snapdec.py); tails decodable exactly with snapdec.decode_block')
        torch.save(out, '/workspace/cx/runs/qtd_v4.pt'); print('saved runs/qtd_v4.pt')
    else:
        d = torch.load('/workspace/cx/runs/qtd_v4.pt', weights_only=False); L = d['L'].numpy(); C0 = d['c0'].numpy(); R = int(sys.argv[2]); B = int(sys.argv[3]); q = np.concatenate([[0], np.cumsum(np.exp(L[R]))]) + C0[R]
        tot = {}; 
        for P in load_blk(R, B, np.flatnonzero(rv == R)[200:206]):
            n, ok, k = decode_block(P, q, A[B])
            for kk in range(0, 5): m = (np.minimum(k, 4) == kk); tot.setdefault(kk, [0, 0]); tot[kk][0] += ok[m].sum(); tot[kk][1] += m.sum()
        print(f'R{R} block {B}: ' + ' | '.join(f'{kk if kk < 4 else "4+"} tail cols: rows {v[1]} exact-unique {v[0] / max(v[1], 1):.4f}' for kk, v in tot.items()), flush=True)
