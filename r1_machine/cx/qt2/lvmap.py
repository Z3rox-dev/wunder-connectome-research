"""Which volume source is which book level?  On rows where the bid (ask) price ladder shifts one rank deeper (a new best level appears: gaps g'_{k+1} = g_k), count for every pair of volume sources (a, b)
how often n'_b == n_a exactly (decoded integers).  usage: lvmap.py REGIME NSEQ"""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
R = int(sys.argv[1]); NS = int(sys.argv[2]); np.set_printoptions(linewidth=250, precision=2, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
qp = torch.load('/workspace/cx/runs/qpx.pt', weights_only=False); PQ = qp['q'].numpy()[R]; PA = [(qp['A0'] / qp['nw']).numpy(), (qp['A1'] / qp['nw']).numpy()]; KN = np.arange(100.0)
qv = torch.load('/workspace/cx/runs/qtd.pt'); sl = np.exp(qv['L'].double().numpy())[R]; cum = np.concatenate([[0], np.cumsum(sl)]); VA = qv['A'].double().numpy(); dsc = qv['dsc'].double().numpy()[R]
def vol(z, blk):
    pc = ndtr(z) * 99; j = np.clip(np.floor(pc), 0, 98).astype(int); u = cum[j] + (pc - j) * sl[j]; return (u @ VA[blk]) / dsc[blk][None]
for sd, (pc0, vc0, blk) in enumerate(((0, 22, 0), (11, 33, 1))):
    C_in = np.zeros((11, 11)); C_out = np.zeros((11, 11)); n_in = n_out = 0; unit = []
    for s in np.flatnonzero(rv == R)[:NS]:
        cols = list(range(pc0, pc0 + 11)) + list(range(vc0, vc0 + 11)); t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in cols]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in cols]).astype(np.float64)
        m = np.round((np.interp(ndtr(z[:, :11]) * 99, KN, PQ)) @ PA[sd].T); d = -m[:, 1:]; g = np.diff(d, axis=1); n = vol(z[:, 11:], blk); unit.append(np.abs(n - np.round(n)).max(1) < .05)
        ins = (g[1:, 1:] == g[:-1, :-1]).all(1) & (d[1:, 1] - d[1:, 0] != g[:-1, 0]) & (g[:-1] != 2).any(1)          # ladder moved one rank deeper (and the book is not fully dense, so the shift is identifiable)
        out = (g[1:, :-1] == g[:-1, 1:]).all(1) & (g[:-1] != 2).any(1) & ~(g[1:] == g[:-1]).all(1)                      # best level removed: ladder moved one rank up
        for msk, C in ((ins, C_in), (out, C_out)):
            i = np.flatnonzero(msk); a = n[i]; b = n[i + 1]; big = np.abs(a) > 3
            C += ((np.abs(b[:, None, :] - a[:, :, None]) < .05) & big[:, :, None]).sum(0)
        n_in += ins.sum(); n_out += out.sum()
    print(f'r{R} side {sd}: rows with integer decoded volumes {np.concatenate(unit).mean():.3f} | ladder one rank DEEPER: {n_in} rows, one rank UP: {n_out} rows')
    for nm, C, nn in (('deeper (new best level): share of rows with n_new[b] == n_old[a], rows a = old source, cols b = new source', C_in, n_in), ('up (best level gone)', C_out, n_out)):
        Cn = C / max(nn, 1); print('  ', nm); print((Cn * 100).round(0).astype(int)); print('   best b for each a:', Cn.argmax(1), '| share', Cn.max(1).round(2))
