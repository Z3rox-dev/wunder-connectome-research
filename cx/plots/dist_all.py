"""All 4 tick regimes: weighted corr of the model by distance (rows) to the NEXT i0 quote change, and weight share per distance bin (V2, routed proxy)."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
def ld(n): return np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32)
P = np.where((reg == 3)[:, None, None], (ld('VAlx_s96') + ld('VAlx_s197')) / 2, (ld('VAkr_s96') + ld('VAkr_s197')) / 2)
bins = [(1, 5), (6, 20), (21, 75), (76, 200), (201, 99999)]; lbl = ['1-5', '6-20', '21-75', '76-200', '200+']
R = {g: [] for g in range(4)}
for i in v2:
    x = np.asarray(VX[i], np.float32); y = np.clip(np.asarray(VY[i], np.float32), -2, 2); m = np.asarray(VM[i]).copy(); m[:99] = False
    ch = np.where(x[:, 110] < -5)[0]; idx = np.arange(L); j = np.searchsorted(ch, idx, side='right')
    nxt = np.where(j < len(ch), ch[np.minimum(j, len(ch) - 1)] - idx, 99999)
    R[reg[i]].append(np.c_[nxt[m], y[m], np.clip(P[i][m], -2, 2)])
def wp(y, p):
    o = []
    for t in range(2):
        w = np.abs(y[:, t]); s = w.sum(); my, mp = (w * y[:, t]).sum() / s, (w * p[:, t]).sum() / s
        o.append((w * (y[:, t] - my) * (p[:, t] - mp)).sum() / np.sqrt((w * (y[:, t] - my) ** 2).sum() * (w * (p[:, t] - mp) ** 2).sum()))
    return np.mean(o)
names = ['tick 0,125', 'tick 0,241', 'tick 0,469', 'large 0,657']; cols = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']; res = {}
for g in range(4):
    A = np.concatenate(R[g]); d, y, p = A[:, 0], A[:, 1:3], A[:, 3:5]; w = np.abs(y).sum(1); tot = w.sum(); res[g] = []
    print(f'{names[g]}: overall corr {wp(y, p):.4f}')
    for (lo, hi), lb in zip(bins, lbl):
        k = (d >= lo) & (d <= hi); res[g].append((w[k].sum() / tot, wp(y[k], p[k])))
        print(f'   next change in {lb:>6} rows: weight share {res[g][-1][0]:.3f}  corr {res[g][-1][1]:.4f}')
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.6), dpi=110); fig.patch.set_facecolor('#fcfcfb'); xs = np.arange(len(bins))
for g in range(4):
    axs[0].bar(xs + (g - 1.5) * 0.2, [s for s, _ in res[g]], 0.18, color=cols[g], label=names[g])
    axs[1].plot(xs, [c for _, c in res[g]], color=cols[g], lw=2, marker='o', ms=7, label=names[g])
axs[0].set_title('Quanto peso sta a quale distanza dal prossimo cambio di prezzo'); axs[0].set_ylabel('quota del peso')
axs[1].set_title('Quanto bene prevediamo a quella distanza'); axs[1].set_ylabel('corrispondenza (corr pesata)')
for a in axs: a.set_xticks(xs, lbl); a.set_xlabel('righe al prossimo cambio di prezzo'); a.set_facecolor('#fcfcfb'); a.grid(alpha=0.25); a.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig('/workspace/cx/plots/png/dist_all_ticks.png'); print('saved')
