"""Low-variance version of the fp16-information premise check (large tick, V2, train-only LE8T x8 as base).
Features = causal signed CHANGE COUNTS of each i0 volume column (n_up - n_down and n_up + n_down over the last 8/64/512 rows):
classic best-queue order-flow counts. In float32 ~40% more rows show a change than in float16 (small orders on huge queues).
Weighted ridge on top of the model (y ~ a p + F b, weights |y|), 2-fold by sequence, WP on scored rows.
Compare: fp32 counts vs fp16 counts (fp16 = what our models see). A gap fp32 > fp16 = information our storage throws away."""
import sys, numpy as np, pyarrow.parquet as pq, multiprocessing as mp
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack')
from common import splits, wcorr_np
D = '/workspace/cx/data/'
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
SEEDS = (300, 400, 500, 600, 700, 800, 900, 1000)
VC = list(range(22, 44))


def counts(x):
    z = x[:, VC]; d = np.vstack([np.zeros((1, len(VC))), np.diff(z, axis=0)])
    up = np.cumsum(d > 0, 0).astype(np.float32); dn = np.cumsum(d < 0, 0).astype(np.float32); out = []
    for k in (8, 64, 512):
        lag = lambda c: c - np.vstack([np.zeros((k, len(VC)), np.float32), c[:-k]])
        u, v = lag(up), lag(dn); out += [u - v, u + v]
    return np.concatenate(out, 1)


def work(i):
    sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
    t = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet').read_row_group(int(i), columns=FEATURE_COLUMNS, use_threads=False)
    x32 = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32); x16 = x32.astype(np.float16).astype(np.float32)
    m = np.load(D + 'valid_m.npy', mmap_mode='r')[i]; y = np.asarray(np.load(D + 'valid_y.npy', mmap_mode='r')[i])
    k = np.flatnonzero(m); k = k[k >= 99]
    return counts(x32)[k], counts(x16)[k], k, y[k]


def ridge_fit(X, y, w, lam):
    Xw = X * w[:, None]; A = X.T @ Xw; A[np.diag_indices_from(A)] += lam; A[0, 0] -= lam; A[1, 1] -= lam      # no penalty on intercept / model column
    return np.linalg.solve(A, Xw.T @ y)


if __name__ == '__main__':
    v2 = np.array(splits()['v2']); ids = np.sort(v2[reg[v2] == 3])
    PA = None
    for s in SEEDS:
        v = np.load(f'/dev/shm/q_LE8T_s{s}.npz')['v'][ids].astype(np.float32); PA = v if PA is None else PA + v
    PA /= len(SEEDS)
    with mp.get_context('spawn').Pool(16) as pool: R = pool.map(work, ids)
    G = np.concatenate([np.full(len(r[3]), j) for j, r in enumerate(R)]); C32 = np.concatenate([r[0] for r in R]); C16 = np.concatenate([r[1] for r in R])
    P = np.concatenate([PA[j][r[2]] for j, r in enumerate(R)]); Y = np.clip(np.concatenate([r[3] for r in R]), -2, 2)
    print(f'large-tick V2: {len(ids)} seqs, {len(Y)} scored rows; mean |count| 64-row window fp32 {np.abs(C32[:, 44:66]).mean():.2f} vs fp16 {np.abs(C16[:, 44:66]).mean():.2f} (n_up+n_down)', flush=True)
    fold = G % 2
    for tgt in (0, 1):
        w = np.abs(Y[:, tgt]); line = f't{tgt}: model {wcorr_np(Y[:, tgt], P[:, tgt]):.4f}'
        for nm, C in (('fp16 counts', C16), ('fp32 counts', C32), ('fp32-only part', C32 - C16)):
            for lam in (1e3, 1e5):
                out = np.zeros(len(Y))
                for f in (0, 1):
                    tr, te = fold != f, fold == f
                    mu, sd = C[tr].mean(0), C[tr].std(0) + 1e-6
                    X = lambda idx: np.c_[np.ones(idx.sum()), P[idx, tgt], P[idx, 1 - tgt], (C[idx] - mu) / sd]
                    b = ridge_fit(X(tr), Y[tr, tgt], w[tr], lam); out[te] = X(te) @ b
                line += f' | {nm} lam{lam:.0e} {wcorr_np(Y[:, tgt], out):.4f}'
        out = np.zeros(len(Y))
        for f in (0, 1):
            tr, te = fold != f, fold == f; X = lambda idx: np.c_[np.ones(idx.sum()), P[idx, tgt], P[idx, 1 - tgt]]
            b = ridge_fit(X(tr), Y[tr, tgt], w[tr], 0.0); out[te] = X(te) @ b
        print(line + f' | model-only affine {wcorr_np(Y[:, tgt], out):.4f}', flush=True)
