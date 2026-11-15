"""Loss decomposition (as scratchpad/dec/dec.py) but cells = rows to next a6 i0 quote change (the label-changing event), and also the
dec.py definition (any change in price cols 0:22). Baseline ens8 on ALL valid."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
D = '/workspace/cx/data/'
VX = np.load(D + 'valid_x.npy', mmap_mode='r'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r')
U = np.load(D + 'valid_unit.npy'); R = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
P = np.load('/tmp/claude-0/-workspace/2873ed23-ad53-4fc5-ba56-4bb5d0505cc6/scratchpad/fresh/ens8_valid.npy', mmap_mode='r')
B = [0, 1, 2, 5, 20, 100, 500, 10 ** 9]; bn = ['0', '1', '2-4', '5-19', '20-99', '100-499', '500+']
ys, ps, rr, ba, bp = [], [], [], [], []
t = np.arange(20000)
def tonext(ch):
    idx = np.where(ch)[0]; nx = np.searchsorted(idx, t, side='right'); return np.where(nx < len(idx), idx[np.minimum(nx, len(idx) - 1)], 10 ** 8) - t
for s in range(1873):
    m = np.asarray(VM[s]).astype(bool).copy(); m[:99] = False
    if not m.any(): continue
    x = np.asarray(VX[s], np.float32); ch = np.r_[False, (x[1:, :22] != x[:-1, :22]).any(1)]; a6 = np.r_[False, x[1:, 110] < -5]
    ys.append(np.clip(np.asarray(VY[s], np.float64)[m], -2, 2)); ps.append(np.clip(np.asarray(P[s], np.float64)[m], -2, 2)); rr.append(np.full(m.sum(), R[s]))
    ba.append(np.digitize(tonext(a6)[m], B) - 1); bp.append(np.digitize(tonext(ch)[m], B) - 1)
y = np.concatenate(ys); p = np.concatenate(ps); r = np.concatenate(rr)
tot = {}
for k in range(2):
    yk, pk = y[:, k], p[:, k]; w = np.abs(yk); W = w.sum()
    yc = yk - (w * yk).sum() / W; pc = pk - (w * pk).sum() / W; sy = np.sqrt((w * yc ** 2).sum() / W); sp = np.sqrt((w * pc ** 2).sum() / W)
    tot[k] = ((w * yc * pc).sum() / W / sy / sp, 0.5 * w * (yc / sy - pc / sp) ** 2 / W, w / W)
rho = np.mean([tot[k][0] for k in range(2)]); E = 0.5 * (tot[0][1] + tot[1][1]); Wt = 0.5 * (tot[0][2] + tot[1][2])
print('global rho %.5f' % rho)
for name, b in (('a6 (label event)', np.concatenate(ba)), ('price-block change (dec.py)', np.concatenate(bp))):
    print('=== cells by rows to next', name)
    for q in range(3):
        for j in range(len(bn)):
            c = (r == q) & (b == j)
            if Wt[c].sum() < 2e-4: continue
            cc = np.mean([np.corrcoef(y[c, k], p[c, k])[0, 1] for k in range(2)])
            print('r%d %-8s w %5.1f%% loss %5.1f%% corr %.3f' % (q, bn[j], 100 * Wt[c].sum(), 100 * E[c].sum() / E.sum(), cc))
        c = r == q; print('r%d ALL      w %5.1f%% loss %5.1f%%' % (q, 100 * Wt[c].sum(), 100 * E[c].sum() / E.sum()))
