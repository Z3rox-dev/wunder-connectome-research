"""Semantics of the dv sources: on rows with a dv event, what happens in the decoded volume block (runs/qtd.pt), the price block and the dp block?"""
import numpy as np, sys, pickle, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
np.set_printoptions(linewidth=250, precision=2, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
D = pickle.load(open('/workspace/cx/qt3/dv_final.pkl', 'rb')); G, Q = D['G'], D['Q']; qt = torch.load('/workspace/cx/runs/qtd.pt'); L = qt['L'].numpy(); A = qt['A'].numpy(); dsc = qt['dsc'].numpy()
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet'); s = int(sys.argv[1]); r = rv[s]; NP = int(sys.argv[2]) if len(sys.argv) > 2 else 12
t = pf.read_row_group(s, columns=FEATURE_COLUMNS[:112]); z = np.column_stack([t[c].to_numpy() for c in FEATURE_COLUMNS[:112]]).astype(np.float64); P = ndtr(z) * 99
def gdv(p): k = np.clip(np.floor(p), 0, 98).astype(int); return G[r][k] + (p - k) * (G[r][k + 1] - G[r][k])
w = np.round(gdv(P[:, 48:52]) @ Q).astype(int)                      # (e, b, f, d)
sl = np.exp(L[r]); cum = np.r_[0, np.cumsum(sl)]
def vol(c0, bi): p = P[:, c0:c0 + 11]; B = np.clip(np.floor(p), 0, 98).astype(int); return ((cum[B] + (p - B) * sl[B]) @ A[bi]) / dsc[r, bi]
nb = vol(22, 0); na = vol(33, 1); dnb = np.diff(nb, axis=0, prepend=nb[:1]); dna = np.diff(na, axis=0, prepend=na[:1]); pc = np.r_[False, (np.diff(z[:, :22], axis=0) != 0).any(1)]
print('regime', r, 'seq', s, '| volume unit check: share of bid increments near integers', np.mean(np.abs(dnb[np.abs(dnb) > .3] - np.round(dnb[np.abs(dnb) > .3])) < .05).round(3))
names = {(1, -1, 0, 0): 'a(e+,b-)', (0, 1, 0, 0): 'b', (0, 0, 1, -1): 'c(f+,d-)', (0, 0, 0, 1): 'd', (1, 0, 0, 0): 'e', (0, 0, 1, 0): 'f', (1, 1, 0, 0): 'e+b', (0, 0, 1, 1): 'f+d'}
sg = np.sign(w); 
for pat, nm in names.items():
    m = np.flatnonzero((sg == np.array(pat)).all(1)); m = m[m > 0]
    if len(m) == 0: continue
    n = np.abs(w[m]).max(1); tb = np.round(dnb[m]); ta = np.round(dna[m]); kb = np.abs(dnb[m]).argmax(1); ka = np.abs(dna[m]).argmax(1)
    sumb = dnb[m].sum(1); suma = dna[m].sum(1); bigb = dnb[m, kb]; biga = dna[m, ka]
    print(f'--- {nm}: rows {len(m)} | price change on row {pc[m].mean():.2f} | bid block: any change {np.mean(np.abs(dnb[m]).max(1) > .3):.2f}, largest-source index hist {np.bincount(kb[np.abs(bigb) > .3], minlength=11)}, corr(largest incr, n) {np.corrcoef(bigb, n * 1.0)[0, 1]:.2f}, share with largest incr == -n: {np.mean(np.abs(bigb + n) < .1):.2f}, == +n: {np.mean(np.abs(bigb - n) < .1):.2f}')
    print(f'       ask block: any change {np.mean(np.abs(dna[m]).max(1) > .3):.2f}, largest-source index hist {np.bincount(ka[np.abs(biga) > .3], minlength=11)}, corr {np.corrcoef(biga, n * 1.0)[0, 1]:.2f}, == -n: {np.mean(np.abs(biga + n) < .1):.2f}, == +n: {np.mean(np.abs(biga - n) < .1):.2f}')
    for i in m[:NP]: print('      row', i, 'w', w[i], 'P' if pc[i] else ' ', '| bid dn', {int(k): float(np.round(dnb[i, k], 1)) for k in np.flatnonzero(np.abs(dnb[i]) > .3)}, '| ask dn', {int(k): float(np.round(dna[i, k], 1)) for k in np.flatnonzero(np.abs(dna[i]) > .3)})
