"""Error budget (V2, routed proxy): where is the missing score?  For each regime x distance-to-next-i0-change bin:
weight share, corr, and the GLOBAL score gain if 10% of the residual in that cell were fixed (p -> p + .1*(b*y - p)).
Plus direction-vs-magnitude oracles per regime: sign oracle (|p| with the true sign) and size oracle (true |b*y| with the model sign)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
def ld(n): return np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32)
P = np.where((reg == 3)[:, None, None], (ld('VAlx_s96') + ld('VAlx_s197')) / 2, (ld('VAkr_s96') + ld('VAkr_s197')) / 2)
bins = [(1, 5), (6, 20), (21, 75), (76, 200), (201, 99999)]; lbl = ['1-5', '6-20', '21-75', '76-200', '200+']
G, DD, YY, PP = [], [], [], []
for i in v2:
    x = np.asarray(VX[i], np.float32); y = np.clip(np.asarray(VY[i], np.float32), -2, 2); m = np.asarray(VM[i]).copy(); m[:99] = False
    ch = np.where(x[:, 110] < -5)[0]; idx = np.arange(L); j = np.searchsorted(ch, idx, side='right')
    nxt = np.where(j < len(ch), ch[np.minimum(j, len(ch) - 1)] - idx, 99999)
    G.append(np.full(m.sum(), reg[i])); DD.append(nxt[m]); YY.append(y[m]); PP.append(np.clip(P[i][m], -2, 2))
G, DD, Y, P = np.concatenate(G), np.concatenate(DD), np.concatenate(YY), np.concatenate(PP)
def wp(y, p):
    o = []
    for t in range(2):
        w = np.abs(y[:, t]); s = w.sum(); my, mp = (w * y[:, t]).sum() / s, (w * p[:, t]).sum() / s
        o.append((w * (y[:, t] - my) * (p[:, t] - mp)).sum() / np.sqrt((w * (y[:, t] - my) ** 2).sum() * (w * (p[:, t] - mp) ** 2).sum()))
    return np.mean(o)
base = wp(Y, P); print(f'GLOBAL V2 routed proxy {base:.5f}')
# per-regime optimal slope b of y on p (weighted), used to put y on the prediction scale
B = np.zeros((4, 2))
for g in range(4):
    for t in range(2):
        k = G == g; w = np.abs(Y[k, t]); B[g, t] = (w * Y[k, t] * P[k, t]).sum() / (w * Y[k, t] ** 2).sum()
names = ['tick .125', 'tick .241', 'tick .469', 'large']
print('\n10%-fix gain on the GLOBAL score (x1e4) per regime x distance bin | weight share of the global weight')
W = np.abs(Y).sum(1); tot = W.sum()
for g in range(4):
    row = []
    for (lo, hi), lb in zip(bins, lbl):
        k = (G == g) & (DD >= lo) & (DD <= hi); Q = P.copy(); Q[k] = P[k] + 0.1 * (B[g] * Y[k] - P[k])
        row.append(f'{lb}: {1e4 * (wp(Y, Q) - base):5.1f} ({W[k].sum() / tot:.3f})')
    print(f'{names[g]:>10} | ' + ' | '.join(row))
print('\nDirection vs size oracles, applied to ONE regime at a time (global gain x1e4) and to rows within 20 rows of a change / beyond')
for g in range(4):
    out = []
    for nm, kk in (('all', G == g), ('near<=20', (G == g) & (DD <= 20)), ('far>20', (G == g) & (DD > 20))):
        Q = P.copy(); Q[kk] = np.abs(P[kk]) * np.sign(Y[kk]); s1 = wp(Y, Q) - base
        Q = P.copy(); Q[kk] = np.sign(P[kk]) * np.abs(B[g] * Y[kk]); s2 = wp(Y, Q) - base
        out.append(f'{nm}: sign-oracle {1e4 * s1:6.0f}  size-oracle {1e4 * s2:6.0f}')
    print(f'{names[g]:>10} | ' + ' | '.join(out))
