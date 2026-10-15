"""Split the gap linear(0.37) -> GRU(0.69): nonlinearity vs memory. 2x2: {linear, MLP} x {current row, + history summaries}."""
import numpy as np, torch
from scipy.signal import lfilter
D = '/workspace/cx/data/'
X = np.load(D + 'train_x.npy', mmap_mode='r'); Y = np.load(D + 'train_y.npy', mmap_mode='r')
rng = np.random.default_rng(2); seqs = rng.choice(len(X), 4000, replace=False); ntr, nva = 2800, 400
HL = (10, 50, 200)
def feats(g):
    x = np.asarray(X[g], dtype=np.float32); out = [x]
    for h in HL:                                    # x minus its trailing EMA (past only): "how far from recent normal"
        a = 1 - 0.5 ** (1 / h); out.append(x - lfilter([a], [1, -(1 - a)], x, axis=0).astype(np.float32))
    return np.concatenate(out, 1)[400::20], np.clip(np.asarray(Y[g][400::20]), -2, 2)
from multiprocessing import Pool
with Pool(24) as pool: P = pool.map(feats, seqs, chunksize=8)
Ftr = np.concatenate([p[0] for p in P[:ntr]]); Ttr = np.concatenate([p[1] for p in P[:ntr]])
Fva = np.concatenate([p[0] for p in P[ntr:ntr + nva]]); Tva = np.concatenate([p[1] for p in P[ntr:ntr + nva]])
Fte = np.concatenate([p[0] for p in P[ntr + nva:]]); Tte = np.concatenate([p[1] for p in P[ntr + nva:]]); del P
mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6; Ftr = (Ftr - mu) / sd; Fte = (Fte - mu) / sd; Fva = (Fva - mu) / sd
print('train', Ftr.shape, 'test', Fte.shape, flush=True)
def wp(p, y):
    w = np.abs(y); y = y - np.sum(w * y) / w.sum(); p = p - np.sum(w * p) / w.sum()
    return np.sum(w * y * p) / np.sqrt(np.sum(w * y * y) * np.sum(w * p * p) + 1e-12)
def score(p, T=None): T = Tte if T is None else T; p = np.clip(p, -2, 2); return np.mean([wp(p[:, k], T[:, k]) for k in (0, 1)])
dev = 'cuda'
def linear(d):                                      # weighted ridge on CPU, normal equations in chunks
    G = np.zeros((d + 1, d + 1)); R = np.zeros((d + 1, 2))
    for i in range(0, len(Ftr), 200000):
        A = np.c_[Ftr[i:i + 200000, :d], np.ones(len(Ftr[i:i + 200000]))].astype(np.float64); y = Ttr[i:i + 200000].astype(np.float64)
        w = np.abs(y) + 0.1
        G += (A * w[:, :1]).T @ A; R[:, 0] += (A * w[:, :1]).T @ y[:, 0]      # weights of t0 for the Gram of both targets (near-identical)
        R[:, 1] += (A * w[:, 1:]).T @ y[:, 1]
    B = np.linalg.solve(G + 1e-2 * np.eye(d + 1), R)
    return score(np.c_[Fte[:, :d], np.ones(len(Fte))].astype(np.float64) @ B)
def mlp(d, ep=10, seed=0, h=256):
    torch.manual_seed(seed)
    xa = torch.tensor(Ftr[:, :d]); ya = torch.tensor(Ttr); xt = torch.tensor(Fte[:, :d]); xv = torch.tensor(Fva[:, :d])
    net = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.GELU(), torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Linear(h, h), torch.nn.GELU(), torch.nn.Linear(h, 2)).to(dev)
    bs = 2048; nb = len(xa) // bs; opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=5e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=ep * nb, pct_start=0.1)
    pred = lambda x: torch.cat([net(x[i:i + 65536].to(dev)) for i in range(0, len(x), 65536)]).cpu().numpy()
    best = (-1, 0, 0)
    for e in range(ep):
        perm = torch.randperm(len(xa))
        for i in range(nb):
            ix = perm[i * bs:(i + 1) * bs]; y = ya[ix].to(dev)
            loss = ((y.abs() + 0.1) * (net(xa[ix].to(dev)) - y) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        with torch.no_grad(): v = score(pred(xv), Tva); best = max(best, (v, score(pred(xt)), e))
    print(f'   [mlp d={d}: epoca scelta {best[2] + 1}/{ep}, val {best[0]:.3f}]', flush=True)
    return best[1]
for name, d in (('solo istante corrente (112 colonne)', 112), ('istante corrente + riassunti della storia (448 colonne)', 448)):
    print(f'{name:58s} lineare {linear(d):.3f}   MLP non lineare {mlp(d):.3f}', flush=True)
