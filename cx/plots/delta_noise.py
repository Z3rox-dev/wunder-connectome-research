"""E1: sampling noise of a paired large-tick difference between two B models on a public-LB-sized sample.
Bootstrap whole large-tick valid sequences (n = 25/50/100% of the test's ~730 large-tick sequences); WP on the same resample for both models;
report SD of delta (large-tick WP and approx global = x 0.27 exchange)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32)
U = np.load(D + 'valid_unit.npy'); big = np.where(np.abs(U - 0.657) < 0.03)[0]
y = np.clip(np.asarray(VY[big]), -2, 2); m = VM[big] * (np.arange(L) >= 99)
def stats(P):   # per-sequence sufficient statistics for the pooled weighted Pearson (per target)
    p = np.clip(P[big], -2, 2); out = []
    for t in range(2):
        w = np.abs(y[..., t]) * m; yy = y[..., t]; pp = p[..., t]
        out.append(np.stack([w.sum(1), (w * yy).sum(1), (w * pp).sum(1), (w * yy * yy).sum(1), (w * pp * pp).sum(1), (w * yy * pp).sum(1)], 1))
    return np.stack(out, 0)          # (2, nseq, 6)
def wp(S):      # S (2, 6) summed
    r = []
    for t in range(2):
        W, Sy, Sp, Syy, Spp, Syp = S[t]; my, mp = Sy / W, Sp / W
        r.append((Syp / W - my * mp) / np.sqrt((Syy / W - my * my) * (Spp / W - mp * mp)))
    return np.mean(r)
A = stats(np.load(f'/dev/shm/q_{sys.argv[1]}.npz')['v'].astype(np.float32)); rng = np.random.default_rng(0)
print('large-tick valid seqs', len(big))
for other in sys.argv[2:]:
    B = stats(np.load(f'/dev/shm/q_{other}.npz')['v'].astype(np.float32)); full = wp(B.sum(1)) - wp(A.sum(1))
    for n in (180, 365, 730):
        d = []
        for _ in range(2000):
            idx = rng.integers(0, len(big), n); d.append(wp(B[:, idx].sum(1)) - wp(A[:, idx].sum(1)))
        d = np.array(d); print(f'{other:12s} vs {sys.argv[1]}: full-valid delta {full:+.4f} | n={n:3d} seqs: SD(delta) large {d.std():.4f} -> global ~{0.27 * d.std():.5f}')
