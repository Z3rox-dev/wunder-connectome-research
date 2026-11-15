"""Volume sources vs book ranks.  On rows where the price ladder of a side moves one rank UP (best level gone: gaps g'[k] = g[k+1]) the volume of rank k+1 becomes the volume of rank k.
The decoded sources carry unknown per-source offsets, so for every ordered pair (a -> b) look at D = n'_b - n_a over those rows: the right pair gives a delta peak.  usage: vrank.py REGIME INSTR(0/1) NSEQ UNIT"""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
R = int(sys.argv[1]); I = int(sys.argv[2]); NS = int(sys.argv[3]); unit = float(sys.argv[4]); np.set_printoptions(linewidth=250, precision=2, suppress=True); lo0 = 52 * I
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
qp = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); PQ = qp['q'].numpy()[R]; PA = [(qp['A0'] / qp['nw']).numpy(), (qp['A1'] / qp['nw']).numpy()]; KN = np.arange(100.0)
qv = torch.load('/workspace/cx/runs/qtd.pt'); sl = np.exp(qv['L'].double().numpy())[R]; cum = np.concatenate([[0], np.cumsum(sl)]); VA = qv['A'].double().numpy()
for sd in (0, 1):
    blk = 2 * I + sd; A_ = []; B_ = []; S_ = []
    for s in np.flatnonzero(rv == R)[:NS]:
        cols = list(range(lo0 + 11 * sd, lo0 + 11 * sd + 11)) + list(range(lo0 + 22 + 11 * sd, lo0 + 33 + 11 * sd)); t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols]).astype(np.float64)
        m = np.round(np.interp(ndtr(z[:, :11]) * 99, KN, PQ) @ PA[sd].T); dl = -m[:, 1:]; g = np.diff(dl, axis=1); pc = ndtr(z[:, 11:]) * 99; j = np.clip(np.floor(pc), 0, 98).astype(int); n = ((cum[j] + (pc - j) * sl[j]) @ VA[blk]) / unit; body = (pc.min(1) > 1) & (pc.max(1) < 98)
        up = (g[1:, :-1] == g[:-1, 1:]).all(1) & (g[:-1] != 2).any(1) & ~(g[1:] == g[:-1]).all(1) & body[1:] & body[:-1]; i = np.flatnonzero(up); A_.append(n[i]); B_.append(n[i + 1])
        same = (z[1:, :11] == z[:-1, :11]).all(1) & body[1:] & body[:-1]; S_.append(n[1:][same] - n[:-1][same])
    A_ = np.concatenate(A_); B_ = np.concatenate(B_); S_ = np.concatenate(S_); frac = np.abs(S_ - np.round(S_)); print(f'r{R} i{I} side {sd}: ladder-up rows {len(A_)} | increments at fixed prices integer within .05 (unit {unit}): {np.mean(frac.max(1) < .05):.3f}')
    for tag, A2, B2 in (('UP (new rank k <- old rank k+1)', A_, B_),):
        C = np.zeros((11, 11)); OFF = np.zeros((11, 11)); NN = np.zeros(11)
        for b in range(11):
            ch = np.abs(np.round(B2[:, b]) - np.round(A2[:, b])) >= 2; NN[b] = ch.sum()      # rows where the new source b really changed
            for a in range(11):
                if a == b or ch.sum() < 30: continue
                D = np.round(B2[ch, b] - A2[ch, a]).astype(np.int64); v, c = np.unique(D, return_counts=True); k = c.argmax(); C[a, b] = c[k] / len(D); OFF[a, b] = v[k]
        print('  ', tag, '| rows where new source b changed:', NN.astype(int)); print('   exact-mode share of n_new[b] - n_old[a], x100 (rows a = old, cols b = new):'); print((C * 100).round(0).astype(int))
        src = C.argmax(0); print('   for each NEW source b, the old source it copies:', src, '| share', C.max(0).round(2), '| offset', OFF[src, np.arange(11)].astype(int))
