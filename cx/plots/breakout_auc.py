"""Event-triggered view of large-tick BREAKOUTS (i0 quote change after >= 60 quiet rows), all valid large-tick seqs.
For lags 1..200 rows before the event: AUC (UP-type vs DOWN-type event, family = sign(t0-t1) just before) of the train-only model's
direction signal (p0-p1) and of candidate raw/decoded indicators. Split: sub-market B (c1) vs A+C. Saves plots/png/breakout_auc_*.png + npz."""
import numpy as np, sys, torch
sys.path.insert(0, '/workspace/cx'); from common import *
from sklearn.metrics import roc_auc_score
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); lt = np.load(D + 'lt_cluster_valid.npy')
P = (np.load('/dev/shm/q_T12H_s96.npz')['v'].astype(np.float32) + np.load('/dev/shm/q_T12H_s197.npz')['v'].astype(np.float32)) / 2
um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
LAGS = np.arange(1, 201)
names = ['model p0-p1', 'decoded i0 best-queue imbalance', 'decoded i0 best bid size', 'decoded i0 best ask size', 'raw i0 bid-ask volume mean',
         'i0 trade cols mean (44-47)', 'decoded i1 best-queue imbalance', 'i1 rows changed (last 20)', 'rows since i0 trade (a5)', 'a2 slow activity']
rec = {c: {n: [] for n in names} for c in ('B', 'AC')}; lab = {'B': [], 'AC': []}
for i in np.where(lt >= 0)[0]:
    x = np.asarray(VX[i], np.float32); y = np.asarray(VY[i], np.float32)
    ch = np.where(x[:, 110] < -5)[0]
    if len(ch) < 2: continue
    gap = np.diff(ch); ev = ch[1:][(gap >= 60)]; ev = ev[(ev >= 300) & (ev < L - 1)]
    if not len(ev): continue
    with torch.no_grad():
        xt = torch.from_numpy(x)[None]; u = um(xt, xt[:, 0]).numpy()[0]
    qb, qa, ib, ia = u[:, 4], u[:, 44 + 10], u[:, 88 + 4], u[:, 132 + 10]
    i1c = np.r_[0, (np.abs(np.diff(x[:, 52:104], axis=0)) > 1e-6).any(1)].astype(np.float32); i1c20 = np.convolve(i1c, np.ones(20), 'full')[:L]
    feats = [P[i][:, 0] - P[i][:, 1], qb - qa, qb, qa, x[:, 22:33].mean(1) - x[:, 33:44].mean(1), x[:, 44:48].mean(1), ib - ia, i1c20, x[:, 109], x[:, 106]]
    c = 'B' if lt[i] == 1 else 'AC'
    for e in ev:
        f = np.sign(y[e - 1, 0] - y[e - 1, 1])
        if f == 0: continue
        lab[c].append(f > 0)
        for n, v in zip(names, feats): rec[c][n].append(v[e - LAGS])
res = {}
for c in ('B', 'AC'):
    yl = np.array(lab[c]); res[c] = {}
    for n in names:
        M = np.array(rec[c][n]); a = np.array([roc_auc_score(yl, M[:, j]) for j in range(len(LAGS))]); res[c][n] = np.maximum(a, 1 - a)
    print(f'{c}: events {len(yl)}  UP share {yl.mean():.3f}')
    for n in names: print(f'   {n:34s} AUC lag1 {res[c][n][0]:.3f}  lag10 {res[c][n][9]:.3f}  lag50 {res[c][n][49]:.3f}  lag200 {res[c][n][199]:.3f}')
np.savez('/workspace/cx/plots/png/breakout_auc.npz', **{f'{c}|{n}': res[c][n] for c in res for n in names})
cols = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#52514e', '#0b0b0b', '#b0aea6']
for c in ('B', 'AC'):
    fig, ax = plt.subplots(figsize=(11, 6), dpi=110); fig.patch.set_facecolor('#fcfcfb'); ax.set_facecolor('#fcfcfb')
    for k, n in enumerate(names): ax.plot(-LAGS, res[c][n], color=cols[k], lw=3 if k == 0 else 1.6, label=n)
    ax.axhline(0.5, color='#b0aea6', lw=0.8); ax.set_xlabel('righe prima della rottura'); ax.set_ylabel('AUC direzione (0.5 = moneta)')
    ax.set_title(f'Rotture del large tick dopo calma - sottogruppo {c}: chi vede arrivare la direzione?'); ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc='upper left', ncol=2, frameon=False); ax.set_ylim(0.48, 0.95); fig.tight_layout(); fig.savefig(f'/workspace/cx/plots/png/breakout_auc_{c}.png')
print('saved')
