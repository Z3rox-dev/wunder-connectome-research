"""Sub-markets inside a small-tick regime: k-means (k=3) on per-sequence stats of the first 2000 rows (train fit), shares train vs valid, and
per-cluster score of an in-period ensemble (V2) and an out-of-period one (all valid).  python plots/smalltick_markets.py REG INPERIOD_SPEC OUTPERIOD_SPEC"""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.decomposition import PCA; from sklearn.cluster import KMeans
g0 = int(sys.argv[1]); s_in, s_out = sys.argv[2], sys.argv[3]; sys.argv = sys.argv[:1]
exec(open('/workspace/cx/plots/v2abs.py').read().split('G = [v2]')[0])
X, _ = load('train'); VX, _ = load('valid'); UT = np.load(D + 'train_unit.npy'); rt = np.argmin(np.abs(UT[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
def stats(A, i):
    x = np.asarray(A[i, :2000, :104], np.float32); d = np.diff(x, axis=0); return np.r_[np.median(x, 0), x.std(0), (np.abs(d) > 1e-6).mean(0)]
rs = np.random.RandomState(0); tid = rs.choice(np.where(rt == g0)[0], min(1500, (rt == g0).sum()), replace=False); vid = np.where(reg == g0)[0]
FT = np.array([stats(X, i) for i in tid]); FV = np.array([stats(VX, i) for i in vid]); mu, sd = FT.mean(0), FT.std(0) + 1e-6
pca = PCA(10, random_state=0).fit((FT - mu) / sd); km = KMeans(3, n_init=10, random_state=0).fit(pca.transform((FT - mu) / sd))
lt, lv = km.labels_, km.predict(pca.transform((FV - mu) / sd))
def ld(spec): return sum(np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32) for n in spec.split('+')) / len(spec.split('+'))
Pi, Po = ld(s_in), ld(s_out); v2s = set(v2.tolist())
print(f'regime {g0}: train {len(tid)} sampled, valid {len(vid)}')
for c in range(3):
    iv = vid[lv == c]; iv2 = np.array([i for i in iv if i in v2s])
    print(f'  cluster {c}: share train {np.mean(lt == c):5.1%} valid {np.mean(lv == c):5.1%} | in-period V2 {wp(iv2, Pi):.4f} (n {len(iv2)}) | out-of-period all valid {wp(iv, Po):.4f} (n {len(iv)})', flush=True)
print(f'  all: in-period V2 {wp(vid[np.isin(vid, v2)], Pi):.4f} | out-of-period {wp(vid, Po):.4f}')
