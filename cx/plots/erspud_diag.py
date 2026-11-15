"""ER-SpUD diagnostic on the volume blocks: with OUR fitted monotone g, compare the 1-sparsity of increments under
(a) the current PNL unmixing W and (b) an ER-SpUD-style W' (rows = solutions of min ||w^T D||_1 s.t. w^T d_r = 1, greedy pick of the sparsest
independent rows). Metric: dominance = max e^2 / sum e^2 per changed row (mean, and share > .9)."""
import numpy as np, torch, sys
sys.path.insert(0, '/workspace/cx'); from common import *
from scipy.optimize import linprog
X, Y = load('train'); sp = splits(); rng = np.random.default_rng(0)
seqs = sp['fit'][:200]; xx = np.asarray(X[seqs]).astype(np.float32)
def dom(S):
    e2 = S ** 2; return e2.max(1) / (e2.sum(1) + 1e-12)
for (lo, hi) in ((22, 33), (33, 44), (74, 85), (85, 96)):
    d = torch.load(f'/workspace/cx/runs/pnl_{lo}_{hi}.pt'); um = Unmix([f'/workspace/cx/runs/pnl_{lo}_{hi}.pt'])
    i, cols, K, a, b = um.blocks[0]
    z1 = torch.tensor(xx[:, 1:, lo:hi].reshape(-1, hi - lo)); z0 = torch.tensor(xx[:, :-1, lo:hi].reshape(-1, hi - lo))
    pxl = (0, 22) if lo < 52 else (52, 74)
    pc = torch.tensor((xx[:, 1:, pxl[0]:pxl[1]] != xx[:, :-1, pxl[0]:pxl[1]]).any(-1).reshape(-1))
    k = (z1 != z0).any(1) & ~pc
    with torch.no_grad(): D = (um.g(0, z1[k], K, a, b) - um.g(0, z0[k], K, a, b)).numpy().astype(np.float64)
    W = d['W'].numpy().astype(np.float64)
    nt = len(D) // 5; Dte, Dtr = D[:nt], D[nt:]
    nz = lambda M: M / (Dtr @ M.T).std(0)[:, None]
    W = nz(W); s0 = dom(Dte @ W.T)
    # ER-SpUD: LP per pivot on a subsample
    sub = Dtr[rng.choice(len(Dtr), min(4000, len(Dtr)), replace=False)]; C = D.shape[1]
    piv = sub[rng.choice(len(sub), 160, replace=False)]; cands = []
    for r in piv:
        # variables w (C, free) and t (N, >=0): min sum t s.t. -t <= sub w <= t, r.w = 1
        N = len(sub); c = np.r_[np.zeros(C), np.ones(N)]
        A = np.block([[sub, -np.eye(N)], [-sub, -np.eye(N)]]); bub = np.zeros(2 * N)
        res = linprog(c, A_ub=A, b_ub=bub, A_eq=np.r_[r, np.zeros(N)][None], b_eq=[1.0], bounds=[(None, None)] * C + [(0, None)] * N, method='highs')
        if res.status == 0: w = res.x[:C]; cands.append(w / np.linalg.norm(w))
    cands = np.array(cands); sc = np.array([np.mean(np.abs(sub @ w) > 1e-3 * np.abs(sub @ w).max()) for w in cands])
    rows = []
    for j in np.argsort(sc):
        w = cands[j]
        if not rows or np.linalg.matrix_rank(np.array(rows + [w]), tol=0.05) > len(rows): rows.append(w)
        if len(rows) == C: break
    W2 = nz(np.array(rows)) if len(rows) == C else np.array(rows); s1 = dom(Dte @ W2.T) if len(rows) == C else np.zeros(1)
    print(f'block {lo}:{hi} rows {len(D)} | current W: dom mean {s0.mean():.3f} share>.9 {np.mean(s0 > .9):.3f} | ER-SpUD rows {len(rows)}/{C}: dom mean {s1.mean():.3f} share>.9 {np.mean(s1 > .9):.3f}', flush=True)
