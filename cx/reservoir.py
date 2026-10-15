"""Discord baseline: frozen random projection 112->F + multiscale causal EMAs (half-lives 1..3000 rows) + weighted ridge readout.
Fit on train (rows weighted by |y| * predicted P(scored)), evaluate on valid with the official metric; also blend with a GRU."""
import sys, numpy as np, time
from multiprocessing import Pool
from common import *
F = int(sys.argv[1]) if len(sys.argv) > 1 else 1024; NTR = int(sys.argv[2]) if len(sys.argv) > 2 else 1000; SEED = 0
alphas = (1.0 - np.exp(-np.log(2.0) / np.geomspace(1.0, 3000.0, F))).astype(np.float32)
proj = (np.random.RandomState(SEED).randn(112, F) / np.sqrt(112)).astype(np.float32)
X, Y = load('train'); VX, VY = load('valid'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); sp = splits()
def feats(x):
    z = x @ proj; s = z[0].copy(); out = np.empty_like(z); a = alphas; b = 1 - a
    for t in range(len(z)): s *= b; s += a * z[t]; out[t] = s
    return out
def tr(g):
    x = np.asarray(X[g], dtype=np.float32); f = feats(x)[99::8]; y = np.clip(np.asarray(Y[g][99::8]), -2, 2); w = np.asarray(PM[g][99::8]).astype(np.float32)
    return f, y, w
BB = None
def va(g):
    x = np.asarray(VX[g], dtype=np.float32); f = feats(x); return (f @ BB[:-1] + BB[-1]).astype(np.float32)
if __name__ == '__main__':
    t0 = time.time(); rng = np.random.default_rng(1); gi = np.sort(rng.choice(sp['fit'], NTR, replace=False))
    with Pool(28) as pool: R = pool.map(tr, gi, chunksize=4)
    Fm = np.concatenate([r[0] for r in R]); Ym = np.concatenate([r[1] for r in R]); Wm = np.concatenate([r[2] for r in R]); del R
    print('train rows', Fm.shape, round(time.time() - t0), 's', flush=True)
    A = np.c_[Fm, np.ones(len(Fm), np.float32)].astype(np.float64); B = []
    for k in range(2):
        w = (np.abs(Ym[:, k]) * (0.1 + Wm))[:, None]; G = (A * w).T @ A; lam = 1e-3 * np.trace(G) / G.shape[0]
        B.append(np.linalg.solve(G + lam * np.eye(G.shape[0]), (A * w).T @ Ym[:, k]))
    B = np.stack(B, 1).astype(np.float32); del A, Fm; BB = B; globals()['BB'] = B
    with Pool(28) as pool: P = np.stack(pool.map(va, range(1873), chunksize=8))
    yv = np.asarray(VY[:]); mv = np.asarray(VM[:]); np.save(f'/dev/shm/v_RES{F}.npy', P.astype(np.float16))
    print(f'RESERVOIR F={F} ntr={NTR}: valid {score(yv, P, mv)[0]:.4f}  V1 {score(yv[sp["v1"]], P[sp["v1"]], mv[sp["v1"]])[0]:.4f}  V2 {score(yv[sp["v2"]], P[sp["v2"]], mv[sp["v2"]])[0]:.4f}  ({round(time.time() - t0)} s)', flush=True)
    G = np.load('/dev/shm/v_G5_gru256.npy').astype(np.float32); base = score(yv, G, mv)[0]
    for a in (0.1, 0.2, 0.3, 0.5):
        Q = (1 - a) * G + a * P * (G.std() / P.std()); print(f'  GRU256 {base:.4f} + reservoir peso {a}: valid {score(yv, Q, mv)[0]:.4f}  V2 {score(yv[sp["v2"]], Q[sp["v2"]], mv[sp["v2"]])[0]:.4f}', flush=True)
