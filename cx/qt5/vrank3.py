"""Volume sources vs book ranks on the LARGE-tick regime (dense ladder): when the bid moves DOWN one tick (best bid level emptied) every bid level moves one rank up: new rank k = old rank k+1.
When it moves UP one tick (new best level): new rank k+1 = old rank k.  For each (old a -> new b): exact-mode share of round(n_new[b] - n_old[a]).  usage: vrank3.py INSTR NSEQ"""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
R = 3; I = int(sys.argv[1]); NS = int(sys.argv[2]); unit = 0.13767; np.set_printoptions(linewidth=250, precision=2, suppress=True); lo0 = 52 * I
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
qp = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); PQ = qp['q'].numpy()[R]; PA0 = (qp['A0'] / qp['nw']).numpy(); KN = np.arange(100.0)
qv = torch.load('/workspace/cx/runs/qtd.pt'); sl = np.exp(qv['L'].double().numpy())[R]; cum = np.concatenate([[0], np.cumsum(sl)]); VA = qv['A'].double().numpy(); ev = {(sd, k): [[], []] for sd in (0, 1) for k in ('up', 'down')}
for s in np.flatnonzero(rv == R)[:NS]:
    t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(lo0, lo0 + 44)]); z = np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(lo0, lo0 + 44)]).astype(np.float64)
    m = np.round(np.interp(ndtr(z[:, :11]) * 99, KN, PQ) @ PA0.T); e = m[:, 0]; d1 = -m[:, 1]; dd = np.diff(d1, prepend=d1[0]); dask = e + dd; dbid = e - dd
    for sd in (0, 1):
        pc = ndtr(z[:, 22 + 11 * sd:33 + 11 * sd]) * 99; j = np.clip(np.floor(pc), 0, 98).astype(int); n = ((cum[j] + (pc - j) * sl[j]) @ VA[2 * I + sd]) / unit; body = (pc.min(1) > 1) & (pc.max(1) < 98); ok = body & np.concatenate([[False], body[:-1]])
        mv = dbid if sd == 0 else -dask          # > 0: the best level of this side moved TOWARDS the mid (new best level, ranks move down); < 0: best level emptied (ranks move up)
        for k, msk in (('up', ok & (mv == -2)), ('down', ok & (mv == 2))):
            i = np.flatnonzero(msk); ev[(sd, k)][0].append(n[i - 1]); ev[(sd, k)][1].append(n[i])
for (sd, k), (a_, b_) in ev.items():
    if k != 'up': continue
    A2 = np.concatenate(a_); B2 = np.concatenate(b_); C = np.zeros((11, 11)); SG = np.zeros((11, 11), int)
    for a in range(11):
        for b in range(11):
            best = 0
            for sg in (1, -1):
                D = np.round(B2[:, b] - sg * A2[:, a]).astype(np.int64); v, c = np.unique(D, return_counts=True)
                if c.max() / len(D) > best: best = c.max() / len(D); SG[a, b] = sg
            C[a, b] = best
    src = C.argmax(0); print(f'r3 i{I} side {sd}, best level emptied ({len(A2)} rows): new source b <- old source a (either sign):'); print('   b      :', np.arange(11)); print('   old a  :', src); print('   sign   :', SG[src, np.arange(11)]); print('   share  :', C.max(0).round(2))
    links = [(int(src[b]), b, int(SG[src[b], b])) for b in range(11) if C[src[b], b] > .2]; print('   links old->new (sign):', links)
