"""11-10 exact QT decode, step A (windowed exact matching).  Two in-bin events of one sequence/block carry the SAME lattice vector (up to sign) iff their p-increments agree
(ratio = +-1 within 3e-4) on every 'guard' column (same bin in both events, body bin, |dz| > 2e-3; at least 5 guards).  For such a pair every column j whose bin differs (b1 vs b2)
gives one exact sample of  log sl_j[b2] - log sl_j[b1] = log|dp_j(e1)| - log|dp_j(e2)|.     Usage: python stepA3.py NSEQ_PER_REGIME NPROC [K]  ->  qt/edges.npz"""
import numpy as np, sys, os, time, pyarrow.parquet as pq
from scipy.special import ndtr
from multiprocessing import Pool
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
NS = int(sys.argv[1]); NP = int(sys.argv[2]); K = int(sys.argv[3]) if len(sys.argv) > 3 else 150
import os
BLOCKS = eval(os.environ.get('BLOCKS', '((22, 33), (33, 44), (74, 85), (85, 96))')); W_ = BLOCKS[0][1] - BLOCKS[0][0]; NG = int(os.environ.get('NG', '5')); ALLC = [c for a, b in BLOCKS for c in range(a, b)]; NBK = len(BLOCKS); TAG = os.environ.get('TAG', '')
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
rs = np.random.RandomState(0); idx = np.sort(np.concatenate([np.flatnonzero(rv == r)[rs.permutation((rv == r).sum())[:NS]] for r in range(4)]))
def work(k):
    pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); out = []; npair = 0; nev = 0
    for s in idx[k::NP]:
        t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in ALLC]); zall = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in ALLC]).astype(np.float64)
        for bi in range(NBK):
            z = zall[:, bi * W_:(bi + 1) * W_]; P = ndtr(z) * 99.0; B = np.clip(np.floor(P), 0, 98).astype(np.int16); dP = P[1:] - P[:-1]; dZ = z[1:] - z[:-1]
            ev = (B[1:] == B[:-1]).all(1) & (dP != 0).any(1); d = dP[ev]; bb = B[1:][ev]; n = len(d); nev += n
            if n < 50: continue
            guard = (np.abs(dZ[ev]) > 2e-3) & (bb >= 1) & (bb <= 97); nz = d != 0
            with np.errstate(divide='ignore', invalid='ignore'): lg = np.log(np.abs(d))
            for off in range(1, min(K, n - 1) + 1):
                same = bb[:-off] == bb[off:]; g = same & guard[:-off] & guard[off:]; ng = g.sum(1)
                cand = (ng >= NG) & ~same.all(1)
                if not cand.any(): continue
                ci = np.flatnonzero(cand); d1 = d[:-off][ci]; d2 = d[off:][ci]; gg = g[ci]
                with np.errstate(divide='ignore', invalid='ignore'): r = np.where(gg, d1 / d2, np.nan)
                sg = np.sign(np.nanmedian(r, 1)); ok = (np.nanmax(np.abs(r - sg[:, None]), 1) < 3e-4)
                # non-guard columns that share a bin must agree at least loosely (2%), zeros must match zeros
                sm = same[ci] & ~gg; z1 = ~nz[:-off][ci]; z2 = ~nz[off:][ci]; ok &= ~(sm & (z1 != z2)).any(1)
                with np.errstate(divide='ignore', invalid='ignore'): r2 = np.where(sm & ~z1 & ~z2, d1 / d2, np.nan)
                ok &= ~(np.abs(r2 - sg[:, None]) > 0.02).any(1)
                if not ok.any(): continue
                ci = ci[ok]; npair += len(ci); diffc = ~same[ci] & nz[:-off][ci] & nz[off:][ci]; pi, cj = np.nonzero(diffc)
                if len(pi) == 0: continue
                i1 = ci[pi]; i2 = i1 + off
                out.append(np.column_stack([np.full(len(pi), bi * W_) + cj, bb[i1, cj], bb[i2, cj], lg[i1, cj] - lg[i2, cj], np.full(len(pi), rv[s])]))
    return (np.concatenate(out) if out else np.zeros((0, 5))), npair, nev
if __name__ == '__main__':
    t0 = time.time()
    with Pool(NP) as p: res = p.map(work, range(NP))
    E = np.concatenate([r[0] for r in res]); print('events', sum(r[2] for r in res), 'matched pairs', sum(r[1] for r in res), 'edge samples', len(E), 'time', round(time.time() - t0), flush=True)
    sw = E[:, 1] > E[:, 2]; E[sw] = np.column_stack([E[sw, 0], E[sw, 2], E[sw, 1], -E[sw, 3], E[sw, 4]])
    np.save(f'/workspace/cx/qt/edges_raw{TAG}.npy', E)
    Lv = np.load('/workspace/cx/qt/Lreg.npy'); np.set_printoptions(linewidth=250, precision=4, suppress=True)
    for r in range(4):
        m = E[:, 4] == r
        if m.sum() < 50: print('regime', r, 'samples', int(m.sum())); continue
        b1 = E[m, 1].astype(int); b2 = E[m, 2].astype(int); pred = Lv[r, b2] - Lv[r, b1]; d = E[m, 3] - pred
        print(f'regime {r}: samples {m.sum()} | agreement with the VOLUME quantile map: |sample - predicted| < 1e-3 in {np.mean(np.abs(d) < 1e-3):.3f}, < 1e-2 in {np.mean(np.abs(d) < 1e-2):.3f} | per block:', [round(float(np.mean(np.abs(d[(E[m, 0] // W_) == b]) < 1e-3)), 3) for b in range(NBK)], 'n', [int(((E[m, 0] // W_) == b).sum()) for b in range(NBK)])
