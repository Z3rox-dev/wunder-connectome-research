"""Assemble trade_decode.pt from dv_final.pkl and verify on sequences NOT used in the fit: integrality, sparsity, the lag identity X(t-1) reported at t == X reported at t-1, fp16 robustness."""
import numpy as np, sys, pickle, torch, pyarrow.parquet as pq
from scipy.special import ndtr
from multiprocessing import Pool
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=250, precision=4, suppress=True)
D = pickle.load(open('/workspace/cx/qt3/dv_final.pkl', 'rb')); G = np.array(D['G']); Q = D['Q']; elo = D['elo']; ehi = D['ehi']
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); COLS = list(range(48, 52)) + list(range(100, 104))
def load(s):
    pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in COLS]); return np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in COLS])
def dec(z, r):
    p = ndtr(z.astype(np.float64)) * 99; k = np.clip(np.floor(p), 0, 98).astype(int); return (G[r][k] + (p - k) * (G[r][k + 1] - G[r][k])) @ Q
if __name__ == '__main__':
    rs = np.random.RandomState(1); stats = {}; NV = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    for r in range(4):
        perm = np.flatnonzero(rv == r)[rs.permutation((rv == r).sum())]; idx = np.sort(perm[30:30 + NV])        # the fit used perm[:30]
        with Pool(3) as p: Z = p.map(load, idx)
        for nm, c0 in (('i0', 0), ('i1', 4)):
            W = [dec(z[:, c0:c0 + 4], r) for z in Z]; w = np.concatenate(W); wr = np.round(w); nz = (wr != 0).any(1); err = np.abs(w - wr).max(1); small = np.abs(wr).max(1) <= 200
            lag1 = np.concatenate([np.abs((x[1:, 0] + x[1:, 1]) - x[:-1, 0]) for x in W]); lag2 = np.concatenate([np.abs((x[1:, 2] + x[1:, 3]) - x[:-1, 2]) for x in W]); act = np.concatenate([(np.round(x[1:]) != 0).any(1) | (np.round(x[:-1]) != 0).any(1) for x in W])
            W16 = np.concatenate([dec(z[:, c0:c0 + 4].astype(np.float16), r) for z in Z]); same16 = (np.round(W16) == wr).all(1)
            neg = (wr[:, 0] < 0).mean() + (wr[:, 2] < 0).mean()
            print(f'regime {r} {nm} ({len(idx)} held-out seqs, {len(w)} rows): non-rest rows {nz.mean():.4f} | all 4 sources within 0.02 of an integer: non-rest rows {np.mean(err[nz] < .02):.5f}, non-rest & |w|<=200 {np.mean(err[nz & small] < .02):.5f}; median/99% error {np.median(err[nz]):.1e}/{np.quantile(err[nz], .99):.1e}'
                  f' | lag identity |X(t-1)@t - X@(t-1)| < 0.05 on active rows: side1 {np.mean(lag1[act] < .05):.5f}, side2 {np.mean(lag2[act] < .05):.5f} | X<0 share {neg:.5f} | fp16 input gives the same integers: non-rest rows {same16[nz].mean():.4f}, |w|<=10 {same16[nz & (np.abs(wr).max(1) <= 10)].mean():.4f}', flush=True)
            x = np.abs(wr[nz]); stats[(r, nm)] = dict(nonrest=float(nz.mean()), mean_abs=x.sum(0) / np.maximum((x > 0).sum(0), 1), q90=np.array([np.quantile(x[:, s][x[:, s] > 0], .9) if (x[:, s] > 0).any() else 0 for s in range(4)]))
    sc = np.array([[np.mean([stats[(r, nm)]['mean_abs'][s] for nm in ('i0', 'i1')]) for s in range(4)] for r in range(4)]); q90 = np.array([[np.mean([stats[(r, nm)]['q90'][s] for nm in ('i0', 'i1')]) for s in range(4)] for r in range(4)])
    torch.save(dict(dv=dict(G=torch.tensor(G), Q=torch.tensor(Q), elo=torch.tensor(elo), ehi=torch.tensor(ehi), rest_p=torch.tensor([(a + b) / 2 for a, b in zip(elo, ehi)]), med=torch.zeros(4, 4), scale_mean_abs_nonzero=torch.tensor(sc), q90_abs_nonzero=torch.tensor(q90),
                            sources='(e, b, f, d): e(t)=X1(t), b(t)=X1(t-1)-X1(t), f(t)=X2(t), d(t)=X2(t-1)-X2(t), integer lots; columns 48-51 (i0) and 100-103 (i1)'),
                    dp=dict(status='not decoded: pooled per-regime 100-quantile map over the 4 dp columns with large atoms (plateaus), integer lattice not solved; see report')), '/workspace/cx/qt3/trade_decode.pt')
    print('mean |w| of non-zero sources per regime (e, b, f, d):\n', sc, '\nsaved /workspace/cx/qt3/trade_decode.pt')
