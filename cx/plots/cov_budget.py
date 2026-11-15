"""Exact budget of the GLOBAL score (V2, routed proxy).  For the pooled weighted Pearson of each target,
corr = sum_i w_i (y_i - ym)(p_i - pm) / sqrt(Syy Spp), so each row group g EARNS C_g (sum over groups = score) and would earn
V_g = sum_g w (y - ym)^2 / Syy with a perfect prediction (sum = 1).  LOST_g = V_g - C_g sums to 1 - score.
Groups: regime x label type (touch/run, up/down, size in ticks) and regime x distance to the next i0 quote change."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx'); from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); TK = np.array([0.125, 0.241, 0.469, 0.657]); reg = np.argmin(np.abs(U[:, None] - TK[None]), 1)
def ld(n): return np.load(f'/dev/shm/q_{n}.npz')['v'].astype(np.float32)
P = np.where((reg == 3)[:, None, None], (ld('VAlx_s96') + ld('VAlx_s197')) / 2, (ld('VAkr_s96') + ld('VAkr_s197')) / 2)
G, DD, YR, Y, PP = [], [], [], [], []
for i in v2:
    x = np.asarray(VX[i], np.float32); yr = np.asarray(VY[i], np.float32); m = np.asarray(VM[i]).copy(); m[:99] = False
    ch = np.where(x[:, 110] < -5)[0]; idx = np.arange(L); j = np.searchsorted(ch, idx, side='right')
    nxt = np.where(j < len(ch), ch[np.minimum(j, len(ch) - 1)] - idx, 99999)
    G.append(np.full(m.sum(), reg[i])); DD.append(nxt[m]); YR.append(np.round(yr[m] / U[i])); Y.append(np.clip(yr[m], -2, 2)); PP.append(np.clip(P[i][m], -2, 2))
G, DD, YT, Y, P = np.concatenate(G), np.concatenate(DD), np.concatenate(YR), np.concatenate(Y), np.concatenate(PP)
C = np.zeros_like(Y); V = np.zeros_like(Y); score = []
for t in range(2):
    w = np.abs(Y[:, t]); ym = (w * Y[:, t]).sum() / w.sum(); pm = (w * P[:, t]).sum() / w.sum()
    dy, dp = Y[:, t] - ym, P[:, t] - pm; Syy, Spp = (w * dy * dy).sum(), (w * dp * dp).sum()
    C[:, t] = w * dy * dp / np.sqrt(Syy * Spp); V[:, t] = w * dy * dy / Syy; score.append(C[:, t].sum())
print(f'GLOBAL score {np.mean(score):.5f} (t0 {score[0]:.5f}, t1 {score[1]:.5f})  -> lost {1 - np.mean(score):.4f}')
c, v = C.mean(1), V.mean(1)                       # per-row contribution to the final (averaged) score
names = ['tick .125', 'tick .241', 'tick .469', 'large']
# label type: direction = sign(t0 - t1); size = max(|t0|,|t1|) in ticks
dirn = np.sign(YT[:, 0] - YT[:, 1]); size = np.abs(YT).max(1)
def show(title, keyfn, labels):
    print(f'\n{title}\n{"":>10} | ' + ' | '.join(f'{l:>22}' for l in labels))
    out = np.zeros((4, len(labels), 3))
    for g in range(4):
        cells = []
        for k, l in enumerate(labels):
            s = (G == g) & keyfn(k); out[g, k] = (v[s].sum(), c[s].sum(), v[s].sum() - c[s].sum())
            cells.append(f'pot {out[g,k,0]:.3f} got {out[g,k,1]:.3f} lost {out[g,k,2]:.3f}')
        print(f'{names[g]:>10} | ' + ' | '.join(f'{x:>22}' for x in cells))
    return out
LT = ['size<=1 (touch)', 'size 2-3', 'size>=4']
lab_out = show('BY LABEL SIZE (ticks)', lambda k: (size <= 1) if k == 0 else ((size >= 2) & (size <= 3)) if k == 1 else (size >= 4), LT)
DB = [(1, 5), (6, 20), (21, 75), (76, 200), (201, 99999)]; DL = ['1-5', '6-20', '21-75', '76-200', '200+']
dis_out = show('BY ROWS TO NEXT i0 QUOTE CHANGE', lambda k: (DD >= DB[k][0]) & (DD <= DB[k][1]), DL)
print('\nlarge tick, by label type x distance (lost):')
for nm, s0 in (('touch', size <= 1), ('run', size >= 2)):
    print(f'  {nm:>5} | ' + ' | '.join(f'{DL[k]}: pot {v[(G==3)&s0&(DD>=DB[k][0])&(DD<=DB[k][1])].sum():.3f} lost {(v-c)[(G==3)&s0&(DD>=DB[k][0])&(DD<=DB[k][1])].sum():.3f}' for k in range(5)))
np.savez('/workspace/cx/plots/png/cov_budget.npz', lab=lab_out, dis=dis_out)
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), dpi=110); fig.patch.set_facecolor('#fcfcfb')
cols = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
for a, out, lbls, ttl in ((axs[0], dis_out, DL, 'Punti persi per distanza dal prossimo cambio di prezzo'), (axs[1], lab_out, LT, 'Punti persi per tipo di movimento (in tick)')):
    xs = np.arange(len(lbls))
    for g in range(4): a.bar(xs + (g - 1.5) * 0.2, 100 * out[g, :, 2], 0.18, color=cols[g], label=names[g])
    a.set_xticks(xs, lbls); a.set_title(ttl); a.set_ylabel('punti di correlazione persi (x100)'); a.set_facecolor('#fcfcfb'); a.grid(alpha=.25, axis='y'); a.legend(frameon=False, fontsize=9)
fig.tight_layout(); fig.savefig('/workspace/cx/plots/png/cov_budget.png'); print('saved')
