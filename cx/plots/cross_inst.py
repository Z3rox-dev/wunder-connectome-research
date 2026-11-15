"""Is there an i0-i1 co-movement relationship whose a-priori knowledge would improve the prediction?
1) per-sequence correlation c of i0 vs i1 price moves (PC1 of each instrument's price-block diffs): distribution, persistence (1st vs 2nd half), regimes;
2) does the model under-use i1? weighted LS correction of the residual on recent i1 moves (sum over last 1/5/20 rows), fit on V1, scored on V2:
   (a) without correlation knowledge, (b) split by ORACLE full-sequence c tercile, (c) split by CAUSAL expanding-window c tercile."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); yv = np.asarray(VY[:]).astype(np.float32); sp = splits()
UV = np.load(D + 'valid_unit.npy'); P = np.load('/dev/shm/q_UT10_s96.npz')['v'].astype(np.float32)
NS = len(VY); rng = np.random.default_rng(0)
def pc1(cols, sample):
    d = np.concatenate([np.diff(np.asarray(VX[i][:, cols], np.float32), axis=0) for i in sample]); d = d[np.abs(d).sum(1) > 0]
    w, v = np.linalg.eigh(np.cov(d.T)); return v[:, -1], w[-1] / w.sum()
smp = rng.choice(NS, 150, replace=False)
v0, e0 = pc1(list(range(0, 22)), smp); v1, e1 = pc1(list(range(52, 74)), smp)
print(f'PC1 share of price-diff variance: i0 {e0:.2f}  i1 {e1:.2f}')
A = np.zeros((NS, L), np.float32); Bm = np.zeros((NS, L), np.float32)
for i in range(NS):
    x = np.asarray(VX[i], np.float32); dx = np.vstack([np.zeros((1, 112), np.float32), np.diff(x, axis=0)])
    A[i] = dx[:, 0:22] @ v0; Bm[i] = dx[:, 52:74] @ v1
def corr(a, b):
    m = (a != 0) | (b != 0); a, b = a[m], b[m]
    return float(np.corrcoef(a, b)[0, 1]) if m.sum() > 50 and a.std() > 0 and b.std() > 0 else 0.0
c_full = np.array([corr(A[i], Bm[i]) for i in range(NS)]); h = L // 2
c_h1 = np.array([corr(A[i, :h], Bm[i, :h]) for i in range(NS)]); c_h2 = np.array([corr(A[i, h:], Bm[i, h:]) for i in range(NS)])
lag = {k: np.array([corr(A[i, k:], Bm[i, :-k]) for i in range(NS)]) for k in (1, 2, 5)}
print(f'per-seq contemporaneous corr(i0 move, i1 move): mean {c_full.mean():+.3f}  sd {c_full.std():.3f}  q10/50/90 {np.percentile(c_full,10):+.3f}/{np.median(c_full):+.3f}/{np.percentile(c_full,90):+.3f}')
print(f'persistence: corr(c first half, c second half) across seqs = {np.corrcoef(c_h1, c_h2)[0,1]:.3f}')
for k, c in lag.items(): print(f'i1 leads i0 by {k} rows: mean corr {c.mean():+.3f} sd {c.std():.3f}')
for u in (0.125, 0.241, 0.469, 0.657):
    s = np.abs(UV - u) < 0.03; print(f'  regime unit {u}: n {s.sum():4d}  mean c {c_full[s].mean():+.3f}  lag1 {lag[1][s].mean():+.3f}')
# causal expanding-window c at each row (cumulative sums over rows with any move)
def causal_c(a, b):
    m = ((a != 0) | (b != 0)).astype(np.float32); n = np.cumsum(m); sa = np.cumsum(a); sb = np.cumsum(b); saa = np.cumsum(a * a); sbb = np.cumsum(b * b); sab = np.cumsum(a * b)
    n = np.maximum(n, 1); cov = sab / n - sa / n * sb / n; va = saa / n - (sa / n) ** 2; vb = sbb / n - (sb / n) ** 2
    c = cov / np.sqrt(np.maximum(va * vb, 1e-12)); c[n < 50] = 0.0; return np.concatenate([[0.0], c[:-1]]).astype(np.float32)   # strictly past
CC = np.stack([causal_c(A[i], Bm[i]) for i in range(NS)])
def cums(z, k): cs = np.cumsum(z, 1); out = cs.copy(); out[:, k:] = cs[:, k:] - cs[:, :-k]; return out
Z = np.stack([cums(Bm, 1), cums(Bm, 5), cums(Bm, 20)], -1)                                 # recent i1 moves (causal, includes current row)
def wp(y, p, m):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); out = []
    for k in range(2):
        w = np.abs(y[..., k]) * m; s = w.sum(); my, mp = (w * y[..., k]).sum() / s, (w * p[..., k]).sum() / s
        out.append((w * (y[..., k] - my) * (p[..., k] - mp)).sum() / np.sqrt((w * (y[..., k] - my) ** 2).sum() * (w * (p[..., k] - mp) ** 2).sum()))
    return float(np.mean(out))
def design(idx, split):
    z = Z[idx]
    if split is None: return z
    t = split[idx]; q = np.percentile(c_full[sp['v1']], [33.3, 66.7]) if split is c_full_rows else np.percentile(CC[sp['v1']][VM[sp['v1']] > 0], [33.3, 66.7])
    g = np.stack([(t < q[0]), (t >= q[0]) & (t < q[1]), (t >= q[1])], -1).astype(np.float32)
    return (z[..., :, None] * g[..., None, :]).reshape(*z.shape[:2], -1)
c_full_rows = np.repeat(c_full[:, None], L, 1)
v1, v2 = sp['v1'], sp['v2']; base = wp(yv[v2], P[v2], VM[v2]); print(f'\nV2 base WP {base:.5f}')
for name, split in (('(a) i1 moves, no corr knowledge', None), ('(b) x ORACLE full-seq corr tercile', c_full_rows), ('(c) x CAUSAL running corr tercile', CC)):
    X1 = design(v1, split); X2 = design(v2, split); P2 = P[v2].copy(); P1 = P[v1]
    for k in range(2):
        y1 = np.clip(yv[v1][..., k], -2, 2); e1 = y1 - np.clip(P1[..., k], -2, 2); w1 = (np.abs(y1) * VM[v1]).ravel()
        F = X1.reshape(-1, X1.shape[-1]); sel = w1 > 0; Fw = F[sel] * w1[sel, None]
        beta = np.linalg.solve(Fw.T @ F[sel] + 1e-3 * np.eye(F.shape[1]), Fw.T @ e1.ravel()[sel])
        P2[..., k] = P2[..., k] + (X2 @ beta)
    print(f'{name:38s}: V2 WP {wp(yv[v2], P2, VM[v2]):.5f}  diff {wp(yv[v2], P2, VM[v2]) - base:+.5f}', flush=True)
