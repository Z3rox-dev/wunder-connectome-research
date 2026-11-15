"""Volume block: most common integer increment patterns at rows where the price block is unchanged. usage: vpat.py REGIME NSEQ"""
import numpy as np, sys, torch, pyarrow.parquet as pq, collections
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
R = int(sys.argv[1]); NS = int(sys.argv[2]); np.set_printoptions(linewidth=250, precision=2, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
qv = torch.load('/workspace/cx/runs/qtd.pt'); sl = np.exp(qv['L'].double().numpy())[R]; cum = np.concatenate([[0], np.cumsum(sl)]); VA = qv['A'].double().numpy()
for blk, (pc0, vc0) in enumerate(((0, 22), (11, 33))):
    D = []
    for s in np.flatnonzero(rv == R)[:NS]:
        cols = list(range(pc0, pc0 + 11)) + list(range(vc0, vc0 + 11)); t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols]).astype(np.float64)
        pc = ndtr(z[:, 11:]) * 99; j = np.clip(np.floor(pc), 0, 98).astype(int); n = (cum[j] + (pc - j) * sl[j]) @ VA[blk]; same = (z[1:, :11] == z[:-1, :11]).all(1) & (pc.min(1)[1:] > 1) & (pc.max(1)[1:] < 98) & (pc.min(1)[:-1] > 1) & (pc.max(1)[:-1] < 98); d = (n[1:] - n[:-1])[same]; D.append(d[np.abs(d).max(1) > 1e-6])
    D = np.concatenate(D); a = np.abs(D[np.abs(D) > 1e-3]); h, e = np.histogram(np.log(a), bins=400); pk = np.flatnonzero((h > .01 * h.max()))[0]; u0 = np.exp(e[pk:pk + 2].mean()); cand = a[np.abs(a / u0 - 1) < .2]; unit = np.median(cand); K = D / unit; Kr = np.round(K); ok = np.abs(K - Kr).max(1) < .05
    print('   dsc of the table:', qv['dsc'].double().numpy()[R, blk].round(4), '| smallest increment cluster', round(float(unit), 5))
    print(f'r{R} block {blk}: events {len(D)} | base unit {unit:.5f} | events integer in that unit {ok.mean():.4f} | sources touched per event (1/2/3/4+): {[round(float(((Kr[ok] != 0).sum(1) == k).mean()), 3) for k in (1, 2, 3)]} {round(float(((Kr[ok] != 0).sum(1) >= 4).mean()), 3)}')
    pair = collections.Counter(); single = collections.Counter(); rat = collections.Counter()
    for row in Kr[ok][:400000]:
        nz = np.flatnonzero(row)
        if len(nz) == 1: single[int(nz[0])] += 1
        elif len(nz) == 2: pair[(int(nz[0]), int(nz[1]))] += 1; r_ = row[nz[1]] / row[nz[0]]; rat[(int(nz[0]), int(nz[1]), 'eq' if r_ == 1 else 'neg' if r_ == -1 else 'b=+-1' if abs(row[nz[1]]) == 1 else 'a=+-1' if abs(row[nz[0]]) == 1 else 'other')] += 1
    print('   single-source events by source:', [single.get(i, 0) for i in range(11)]); print('   top source pairs:', pair.most_common(14)); print('   pair types:', rat.most_common(16))
