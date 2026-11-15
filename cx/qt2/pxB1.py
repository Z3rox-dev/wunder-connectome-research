"""Price block, step B1: recover the orthogonal mixing per side from the integer lattice of increments (r0 + r1, maps from G3.npz), then test integrality of the decoded STATES in every regime.
Lattice per side (units of |w|): one special source e* (the echo) + 10 level coordinates; minimal vectors of the level part searched among pairwise sums/differences of frequent increments."""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
NS = int(sys.argv[1]); np.set_printoptions(linewidth=250, precision=3, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); cols = list(range(22)) + list(range(52, 74))
g = np.load('/workspace/cx/qt2/G3.npz'); DQ = g['dq']; w = g['w']; nw = np.sqrt((w[:11] ** 2).sum()); QQ = [np.concatenate([[0], np.cumsum(DQ[r])]) for r in range(4)]
def useq(s, R):
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols]).astype(np.float64); P = ndtr(z) * 99
    return np.interp(P, np.arange(100.0), QQ[R]) / nw, (P.min(1) >= 1 - 1e-9) & (P.max(1) <= 98 + 1e-9)
rs = np.random.RandomState(3); A = {}
for sd in (0, 1):
    es = w[sd * 11:sd * 11 + 11] / nw; cnt = {}
    for R in (0, 1):
        for s in np.flatnonzero(rv == R)[rs.permutation((rv == R).sum())[:NS]]:
            u, ok = useq(s, R)
            for i0 in (0, 22):
                uu = u[:, i0 + sd * 11:i0 + sd * 11 + 11]; d = uu[1:] - uu[:-1]; m = (np.abs(d).max(1) > 1e-6) & ok[1:] & ok[:-1]; d = d[m]; n2 = (d ** 2).sum(1); d = d[np.abs(n2 - np.round(n2)) < 2e-3]
                key, c = np.unique(np.round(d * 2000).astype(np.int64), axis=0, return_counts=True)
                for k_, c_ in zip(map(bytes, key), c): cnt[k_] = cnt.get(k_, 0) + c_
    keys = sorted(cnt, key=cnt.get, reverse=True)[:1500]; V = np.array([np.frombuffer(k_, np.int64) for k_ in keys]) / 2000.0; print(f'side {sd}: distinct integer-norm increments {len(cnt)}, using top {len(V)} (counts {cnt[keys[0]]}..{cnt[keys[-1]]})')
    Vp = V - (V @ es)[:, None] * es[None]; cand = []
    for a in range(0, len(Vp), 100):
        for sgn in (1, -1):
            S = Vp[a:a + 100, None] + sgn * Vp[None]; n2 = (S ** 2).sum(-1); m = np.abs(n2 - 4) < 5e-3; cand.append(S[m])
    cand = np.concatenate(cand); cand = cand * np.sign(cand[:, np.abs(cand).argmax(1)[0]] if False else np.take_along_axis(cand, np.abs(cand).argmax(1)[:, None], 1))
    uq, c = np.unique(np.round(cand, 3), axis=0, return_counts=True); print('   candidate norm-2 level vectors (up to sign):', len(uq), '| counts', np.sort(c)[::-1][:14])
    # also look at norm^2 = 1 and 2 candidates
    for tgt in (1, 2):
        cc = []
        for a in range(0, len(Vp), 100):
            S = Vp[a:a + 100, None] - Vp[None]; n2 = (S ** 2).sum(-1); cc.append(S[np.abs(n2 - tgt) < 5e-3])
        cc = np.concatenate(cc); print(f'   differences with squared norm {tgt} orthogonal to e*: {len(cc)}')
    o = np.argsort(-c); F = []
    for i in o:
        v = uq[i] / 2
        if all(abs(v @ f) < 1e-2 for f in F): F.append(v)
        if len(F) == 10: break
    F = np.array(F); print('   orthonormal level directions found:', len(F), '| Gram error', np.abs(F @ F.T - np.eye(len(F))).max().round(5))
    B = np.vstack([es[None], F]); C = V @ B.T; print('   coordinates of the top increments integer within .01:', np.mean(np.abs(C - np.round(C)).max(1) < .01).round(4))
    # sign convention: uniform shift (norm^2 11, +1 on e*) has all coordinates +1
    uni = V[(np.abs((V ** 2).sum(1) - 11) < .01) & (np.abs(V @ es - 1) < .01)]; cu = uni @ B.T; best = cu[np.argmax((np.abs(np.abs(cu) - 1) < .01).sum(1))]; print('   uniform shift coordinates:', best.round(2)); B = B * np.where(best < 0, -1, 1)[:, None]; A[sd] = B
np.savez('/workspace/cx/qt2/A_px.npz', A0=A[0], A1=A[1], nw=nw)
for R in range(4):
    ok_all = []; base = None
    for s in np.flatnonzero(rv == R)[:8]:
        u, ok = useq(s, R); m = np.concatenate([u[:, 0:11] @ A[0].T, u[:, 11:22] @ A[1].T], 1); fr = np.abs(m - np.round(m)); ok_all.append((fr[ok] < .02).all(1))
        if base is None: st, c = np.unique(np.round(m, 2), axis=0, return_counts=True); base = st[c.argmax()]
    print(f'r{R}: rows (no column in the extreme bins) with all 22 decoded coordinates integer within .02: {np.concatenate(ok_all).mean():.4f}\n   most frequent state: bid {base[:11]}\n                        ask {base[11:]}')
