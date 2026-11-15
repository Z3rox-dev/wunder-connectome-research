"""Is there predictive information below float16 precision?  Regress the model residual (y - p) on the float32-minus-float16
input residuals (raw 112 cols and unmixed ds) plus their interaction with the sign of change; fit on half the sequences, test on the other half."""
import sys, numpy as np, torch, pyarrow.parquet as pq
sys.path.insert(0, '/workspace/cx'); from common import *
um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
p = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); X16 = np.load(D + 'valid_x.npy', mmap_mode='r'); VY = np.load(D + 'valid_y.npy', mmap_mode='r')
VM = np.load(D + 'valid_m.npy', mmap_mode='r'); P = np.load('/dev/shm/q_ENS_T12H3b.npz')['v']
rs = np.random.RandomState(0); G = np.sort(rs.choice(1873, 240, replace=False))
F, R, W = [], [], []
for g in G:
    t = p.read_row_group(g).to_pandas(); cols = [c for c in t.columns if c not in ('seq_ix', 'step_in_seq', 'need_prediction', 'is_scored', 't0', 't1')]
    x32 = t[cols].to_numpy(np.float32); x16 = np.asarray(X16[g], np.float32)
    with torch.no_grad():
        o32 = um(torch.from_numpy(x32)[None], torch.from_numpy(x32[:1]))[0].numpy(); o16 = um(torch.from_numpy(x16)[None], torch.from_numpy(x16[:1]))[0].numpy()
    d32 = np.diff(x32, axis=0, prepend=x32[:1]); d16 = np.diff(x16, axis=0, prepend=x16[:1])
    f = np.concatenate([(x32 - x16) * 1000, (d32 - d16) * 1000, (o32 - o16)], 1)
    m = np.asarray(VM[g], np.float32) * (np.arange(L) >= 99); s = m > 0.05
    y = np.clip(np.asarray(VY[g], np.float32), -2, 2); pr = np.clip(P[g].astype(np.float32), -2, 2)
    F.append(f[s]); R.append((y - pr)[s]); W.append((m[s, None] * np.abs(y[s])))
half = len(G) // 2; n1 = sum(len(a) for a in F[:half])
F = np.concatenate(F); R = np.concatenate(R); W = np.concatenate(W); F = np.nan_to_num(F); sd = F[:n1].std(0) + 1e-9; F = F / sd
print('rows', len(F), 'features', F.shape[1])
for t in range(2):
    w = W[:, t]; A = F[:n1] * np.sqrt(w[:n1, None]); b = R[:n1, t] * np.sqrt(w[:n1])
    for lam in (10.0, 1000.0):
        beta = np.linalg.solve(A.T @ A + lam * np.eye(F.shape[1]), A.T @ b)
        pr = F[n1:] @ beta; r = R[n1:, t]; ww = w[n1:]
        r2 = 1 - (ww * (r - pr) ** 2).sum() / (ww * r ** 2).sum()
        print(f't{t} ridge {lam:6.0f}: out-of-sample weighted R2 of residual from sub-float16 info = {r2:+.5f}')
