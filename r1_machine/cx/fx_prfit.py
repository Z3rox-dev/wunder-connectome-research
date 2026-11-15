"""Final state classifier for the r3 readout: logistic regression per stage (first 99 / 400 / 1000 / 3000 rows) on ALL train r3 sequences (label 0) vs ALL valid r3 sequences (label 1).
Writes /workspace/out/pr_r3.npz (pr_n, pr_mu, pr_sd, pr_w, pr_b, pr_ro, pr_thr) and checks that float32 parquet rows cast to fp16 reproduce the local arrays.
usage: fx_prfit.py W_TRAIN W_VALID"""
import numpy as np, sys
from sklearn.linear_model import LogisticRegression
wt, wv = float(sys.argv[1]), float(sys.argv[2])
Z = np.load('/dev/shm/fx_period3_r3.npz'); FT, FV, NS = Z['FT'], Z['FV'], Z['NS']; K = len(NS)
mu = np.zeros((K, 448)); sd = np.zeros((K, 448)); w = np.zeros((K, 448)); b = np.zeros(K)
for k in range(K):
    X = np.concatenate([FT[k], FV[k]]); y = np.concatenate([np.zeros(len(FT[k])), np.ones(len(FV[k]))]); mu[k] = X.mean(0); sd[k] = X.std(0) + 1e-6
    m = LogisticRegression(C=0.03, class_weight='balanced', max_iter=8000).fit((X - mu[k]) / sd[k], y); w[k] = m.coef_[0]; b[k] = m.intercept_[0]
    lg = ((X - mu[k]) / sd[k]) @ w[k] + b[k]; print(f'stage {int(NS[k]):5d} rows: in-sample train called train {float((lg[y == 0] < 0).mean()):.3f}  valid called valid {float((lg[y == 1] >= 0).mean()):.3f}')
np.savez('/workspace/out/pr_r3.npz', pr_n=NS.astype(np.int32), pr_mu=mu, pr_sd=sd, pr_w=w, pr_b=b, pr_ro=np.array([wt, wv], np.float32), pr_thr=np.array([0.5]))
print('saved /workspace/out/pr_r3.npz  ro', wt, wv)
# fp16 check: parquet float32 rows -> float16 == local valid_x.npy ?
import pyarrow.parquet as pq
sys.path.insert(0, '/workspace/wnn_connectome_starterpack')
from utils import FEATURE_COLUMNS as FC
PF = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); VX = np.load('/workspace/cx/data/valid_x.npy', mmap_mode='r'); bad = 0; tot = 0
for g in (0, 7, 311, 1500, 1872):
    t = PF.read_row_group(g, columns=FC).to_pandas().values.astype(np.float32)
    with np.errstate(all='ignore'): a = t[:3000].astype(np.float16)
    l = np.asarray(VX[g, :3000]); same = (a == l) | (np.isnan(a) & np.isnan(l)); bad += int((~same).sum()); tot += same.size
print('parquet float32 -> fp16 against local valid_x.npy: mismatching values', bad, 'of', tot)
