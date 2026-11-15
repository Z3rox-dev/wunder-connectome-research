"""Where does the global weighted Pearson lose? Production-style students (ste8) on V2.
1-rho = 0.5 * sum_w (y/sy - p'/sp)^2 / W  (centered, standardized) -> additive per-cell shares.
Cells: regime x rows-to-next-i0-quote-change (non-causal descriptor: where information is missing)."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import splits
D = '/workspace/cx/data/'; v2 = np.asarray(splits()['v2'])
VX = np.load(D + 'valid_x.npy', mmap_mode='r'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
U = np.load(D + 'valid_unit.npy'); R = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)[v2]
P = np.load('/dev/shm/ste8_v2.npy', mmap_mode='r')
B = [0, 1, 2, 5, 20, 100, 500, 10 ** 9]; bn = ['0', '1', '2-4', '5-19', '20-99', '100-499', '500+']
ys, ps, ws, rr, bb = [], [], [], [], []
for i, s in enumerate(v2):
    m = np.asarray(VM[s]).astype(bool)
    if not m.any(): continue
    x = np.asarray(VX[s, :, :22], np.float32); ch = np.r_[False, (x[1:] != x[:-1]).any(1)]
    idx = np.where(ch)[0]; t = np.arange(20000); nx = np.searchsorted(idx, t, side='right'); nxt = np.where(nx < len(idx), idx[np.minimum(nx, len(idx) - 1)], 10 ** 8) - t
    y = np.clip(np.asarray(VY[s], np.float64)[m], -2, 2); p = np.clip(np.asarray(P[i], np.float64)[m], -2, 2)
    ys.append(y); ps.append(p); rr.append(np.full(m.sum(), R[i])); bb.append(np.digitize(nxt[m], B) - 1)
y = np.concatenate(ys); p = np.concatenate(ps); r = np.concatenate(rr); b = np.concatenate(bb)
tot = {}
for k in range(2):
    yk, pk = y[:, k], p[:, k]; w = np.abs(yk); W = w.sum()
    yc = yk - (w * yk).sum() / W; pc = pk - (w * pk).sum() / W; sy = np.sqrt((w * yc ** 2).sum() / W); sp = np.sqrt((w * pc ** 2).sum() / W)
    rho = (w * yc * pc).sum() / W / sy / sp; e = 0.5 * w * (yc / sy - pc / sp) ** 2 / W
    tot[k] = (rho, e, w / W)
rho = np.mean([tot[k][0] for k in range(2)]); E = 0.5 * (tot[0][1] + tot[1][1]); Wt = 0.5 * (tot[0][2] + tot[1][2])
print('global rho %.5f  loss 1-rho %.5f' % (rho, 1 - rho))
print('%-4s %-8s %7s %8s %8s %7s' % ('reg', 'next-chg', 'weight', 'loss', 'loss/w', 'corr'))
for q in range(4):
    for j in range(len(bn)):
        c = (r == q) & (b == j)
        if Wt[c].sum() < 1e-4: continue
        cc = np.mean([np.corrcoef(y[c, k], p[c, k])[0, 1] if c.sum() > 10 else np.nan for k in range(2)])
        print('r%d   %-8s %6.1f%% %7.1f%% %8.2f %7.3f' % (q, bn[j], 100 * Wt[c].sum(), 100 * E[c].sum() / E.sum(), E[c].sum() / Wt[c].sum() / (E.sum()), cc))
    c = r == q; print('r%d   ALL      %6.1f%% %7.1f%%' % (q, 100 * Wt[c].sum(), 100 * E[c].sum() / E.sum()))
