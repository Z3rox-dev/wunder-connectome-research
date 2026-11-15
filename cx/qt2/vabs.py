"""Volume block: additive constant of the map per regime (integrality of the decoded LEVELS in base units), then the rank-shift test: when the price ladder moves one rank, do the volume sources move with it?
usage: vabs.py REGIME NSEQ"""
import numpy as np, sys, torch, pyarrow.parquet as pq
from scipy.special import ndtr
sys.path.insert(0, '/workspace/wnn_connectome_starterpack'); from utils import FEATURE_COLUMNS
R = int(sys.argv[1]); NS = int(sys.argv[2]); np.set_printoptions(linewidth=250, precision=2, suppress=True)
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1); pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
qp = torch.load('/workspace/cx/runs/qpx.pt', weights_only=False); PQ = qp['q'].numpy()[R]; PA = [(qp['A0'] / qp['nw']).numpy(), (qp['A1'] / qp['nw']).numpy()]; KN = np.arange(100.0)
qv = torch.load('/workspace/cx/runs/qtd.pt'); sl = np.exp(qv['L'].double().numpy())[R]; cum = np.concatenate([[0], np.cumsum(sl)]); VA = qv['A'].double().numpy()
seqs = np.flatnonzero(rv == R)[:NS]; Z = []
for s in seqs: t = pf.read_row_group(int(s), columns=[FEATURE_COLUMNS[c] for c in range(44)]); Z.append(np.column_stack([t[FEATURE_COLUMNS[c]].to_numpy() for c in range(44)]).astype(np.float64))
def vol(z, blk): pc = ndtr(z) * 99; j = np.clip(np.floor(pc), 0, 98).astype(int); return (cum[j] + (pc - j) * sl[j]) @ VA[blk], (pc.min(1) > 1) & (pc.max(1) < 98)
# base unit from increments (both blocks), then the constant
N = [[], []]; OK = [[], []]
for z in Z:
    for blk in (0, 1): n, ok = vol(z[:, 22 + 11 * blk:33 + 11 * blk], blk); N[blk].append(n); OK[blk].append(ok)
d = np.concatenate([np.diff(n, axis=0)[ok[1:] & ok[:-1]] for blk in (0, 1) for n, ok in zip(N[blk], OK[blk])]); a = np.abs(d[np.abs(d) > 1e-3]); a = a[np.random.RandomState(0).permutation(len(a))[:20000]]
ug = np.exp(np.linspace(np.log(np.quantile(a, .001) / 3), np.log(np.quantile(a, .5)), 4000)); sh = np.array([np.mean(np.abs(a / u_ - np.round(a / u_)) < .03) for u_ in ug]); unit = ug[np.flatnonzero(sh > .9)[-1]] if (sh > .9).any() else ug[sh.argmax()]
fine = unit * np.linspace(.99, 1.01, 2001); unit = fine[np.argmin([np.mean(np.abs(a / u_ - np.round(a / u_))) for u_ in fine])]
K = d[np.abs(d).max(1) > 1e-3] / unit; print(f'r{R}: base unit {unit:.6f} | increments integer within .05: {np.mean(np.abs(K - np.round(K)).max(1) < .05):.4f}')
T = [VA[blk].sum(0) / unit for blk in (0, 1)]; S = np.concatenate([np.concatenate([n[o0 & o1] for n, o0, o1 in zip(N[blk], OK[0], OK[1])])[::7] for blk in (0, 1)], 1) / unit; TT = np.concatenate(T); S = S[:20000]
grid = np.arange(-3000, 3000, .002) * unit; cost = np.concatenate([np.abs((S[None, :400] + gg[:, None, None] / 1 * TT[None, None]) - np.round(S[None, :400] + gg[:, None, None] * TT[None, None])).max(-1).mean(1) for gg in np.array_split(grid, 3000)])
j = cost.argmin(); c0 = grid[j]; X = S + c0 * TT[None]; fr = np.abs(X - np.round(X)).max(1); print(f'   constant c0 = {c0:.4f}: mean max-deviation on the scan sample {cost[j]:.4f} (typical {np.median(cost):.3f}) | rows with all 22 volume coordinates integer within .05: {np.mean(fr < .05):.4f}')
Xr = np.round(X); print('   bid sources: min', Xr[:, :11].min(0), '\n               median', np.median(Xr[:, :11], 0), '\n   ask sources: min', Xr[:, 11:].min(0), '\n               median', np.median(Xr[:, 11:], 0))
for sd in (0, 1):
    Cin = np.zeros((11, 11)); Cup = np.zeros((11, 11)); nin = nup = 0
    for z, n, ok in zip(Z, N[sd], OK[sd]):
        m = np.round(np.interp(ndtr(z[:, 11 * sd:11 * sd + 11]) * 99, KN, PQ) @ PA[sd].T); dl = -m[:, 1:]; g = np.diff(dl, axis=1); v = np.round(n / unit + c0 * T[sd][None]); good = ok[1:] & ok[:-1]
        ins = (g[1:, 1:] == g[:-1, :-1]).all(1) & (g[:-1] != 2).any(1) & ~(g[1:] == g[:-1]).all(1) & good; up = (g[1:, :-1] == g[:-1, 1:]).all(1) & (g[:-1] != 2).any(1) & ~(g[1:] == g[:-1]).all(1) & good
        for msk, C in ((ins, Cin), (up, Cup)):
            i = np.flatnonzero(msk); a_ = v[i]; b_ = v[i + 1]; C += ((b_[:, None, :] == a_[:, :, None]) & (a_ > 5)[:, :, None]).sum(0) / 1.0
        nin += ins.sum(); nup += up.sum()
    print(f'side {sd}: ladder one rank deeper {nin} rows: best new source b for each old source a: {(Cin / max(nin, 1)).argmax(1)} share {(Cin / max(nin, 1)).max(1).round(2)}'); print(f'        ladder one rank up {nup} rows: best new source b for each old source a: {(Cup / max(nup, 1)).argmax(1)} share {(Cup / max(nup, 1)).max(1).round(2)}')
