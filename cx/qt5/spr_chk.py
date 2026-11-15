"""How often does the package's linear spread decoder (sw) give the exact spread class?  Exact spread = d1 (half ticks = ticks of spread) from the price decode."""
import numpy as np, sys, torch, zipfile, io, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=250, precision=3, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
z = dict(np.load(io.BytesIO(zipfile.ZipFile('/workspace/submission_RT85_qtdA_int8.zip').read('weights.npz')))); sw = z['sw']; print('sw shape', sw.shape)
qp = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); A0 = (qp['A0'] / qp['nw']).numpy(); KN = np.arange(100.0)
for R in range(4):
    X = np.concatenate([np.column_stack([pf.read_row_group(int(s), columns=FEATURE_COLUMNS[:22])[c].to_numpy() for c in FEATURE_COLUMNS[:22]]) for s in np.flatnonzero(rv == R)[100:112]]).astype(np.float32)
    lin = np.clip(np.rint(X @ sw[R][:22] + sw[R][22]).astype(int) - 1, 0, 3); d1 = np.round(-(np.interp(ndtr(X[:, :11].astype(np.float64)) * 99, KN, qp['q'].numpy()[R]) @ A0[1])); ex = np.clip(d1.astype(int) - 1, 0, 3)
    C = np.zeros((4, 4), int); np.add.at(C, (ex, lin), 1); print(f'r{R}: exact spread distribution (1,2,3,>=4 ticks): {(np.bincount(ex, minlength=4) / len(ex)).round(3)} | linear decoder agrees: {np.mean(lin == ex):.4f} | per exact class: {(np.diag(C) / np.maximum(C.sum(1), 1)).round(3)} | spread >= 5 ticks: {np.mean(d1 >= 5):.3f}, odd spread share {np.mean(d1 % 2 == 1):.3f}')
