"""dv block: sign patterns of non-rest rows, 1-D-ness inside each pattern, most frequent non-rest states; also saves pooled samples per regime for later fits."""
import numpy as np, sys, pyarrow.parquet as pq
from scipy.special import ndtr
from multiprocessing import Pool
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
np.set_printoptions(linewidth=250, precision=3, suppress=True)
COLS = list(range(44, 52)) + list(range(96, 104)); NSQ = int(sys.argv[1]) if len(sys.argv) > 1 else 30
def load(s):
    pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in COLS])
    return np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in COLS]).astype(np.float64)
if __name__ == '__main__':
    rs = np.random.RandomState(1)
    for r in range(4):
        idx = np.sort(np.flatnonzero(rv == r)[rs.permutation((rv == r).sum())[:NSQ]])
        with Pool(3) as p: Z = np.concatenate(p.map(load, idx))
        P = ndtr(Z) * 99; np.save(f'/workspace/cx/qt3/P_r{r}.npy', P.astype(np.float64)[:, :]) if NSQ <= 40 else None
        for nm, c0 in (('i0', 4), ('i1', 12)):
            dv = P[:, c0:c0 + 4]; rest = np.median(dv, 0); nr = (np.abs(dv - rest) > 1e-6).any(1); X = dv[nr]; sg = np.sign(np.round(X - rest, 6)).astype(int)
            code = ((sg + 1) * (3 ** np.arange(4))).sum(1); uc, cnt = np.unique(code, return_counts=True); o = np.argsort(-cnt)
            print(f'=== regime {r} {nm}: rest {rest}, nonrest rows {nr.mean():.3f} ({nr.sum()}); sign patterns (share): ' + ' '.join(f'{tuple(((u // 3 ** np.arange(4)) % 3 - 1).tolist())}:{c / nr.sum():.3f}' for u, c in zip(uc[o][:10], cnt[o][:10])))
            for u in uc[o][:6]:
                m = code == u; Y = np.abs(X[m] - rest); rk = np.argsort(np.argsort(Y, 0), 0); cc = np.corrcoef(rk.T); us, c2 = np.unique(np.round(X[m], 3), axis=0, return_counts=True); o2 = np.argsort(-c2)[:4]
                print(f'   pattern {tuple(((u // 3 ** np.arange(4)) % 3 - 1).tolist())} n={m.sum()} distinct={len(us)} rank-corr col0 vs others {cc[0, 1:].round(4)} | top states: ' + ' ; '.join(f'{us[k]} ({c2[k] / m.sum():.3f})' for k in o2))
