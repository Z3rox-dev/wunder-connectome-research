"""Eyeball examples: large-tick quiet periods (>= 300 rows without i0 quote change) that end in a RUN (label size >= 2 ticks), V2 seqs.
Per example (400 rows before the run + 30 after): decoded best bid / ask queue sizes, model direction p0-p1 (train-only T12H), i0 trade rows, i1 changed rows.
Saves plots/png/run_examples_{up,down}.png (6 examples each)."""
import numpy as np, sys, torch
sys.path.insert(0, '/workspace/cx'); from common import *
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
VX, _ = load('valid'); VY = np.load(D + 'valid_y.npy', mmap_mode='r'); v2 = splits()['v2']
U = np.load(D + 'valid_unit.npy'); reg = np.argmin(np.abs(U[:, None] - np.array([0.125, 0.241, 0.469, 0.657])[None]), 1)
P = (np.load('/dev/shm/q_T12H_s96.npz')['v'].astype(np.float32) + np.load('/dev/shm/q_T12H_s197.npz')['v'].astype(np.float32)) / 2
um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44), (74, 85), (85, 96))])
rng = np.random.default_rng(3); ex = {1: [], -1: []}
for i in rng.permutation(v2[reg[v2] == 3]):
    if min(len(ex[1]), len(ex[-1])) >= 6: break
    x = np.asarray(VX[i], np.float32); y = np.asarray(VY[i], np.float32); yt = np.round(y / 0.657)
    ch = np.where(x[:, 110] < -5)[0]; gap = np.diff(ch); cand = ch[1:][gap >= 300]; cand = cand[(cand >= 1000) & (cand < L - 40)]
    for e in cand[:2]:
        t = yt[e - 1]; d = int(np.sign(t[0] - t[1]))
        if np.abs(t).max() < 2 or d == 0 or len(ex[d]) >= 6: continue
        with torch.no_grad(): xt = torch.from_numpy(x)[None]; u = um(xt, xt[:, 0]).numpy()[0]
        r = np.arange(e - 400, e + 30); tr = (np.abs(np.diff(x[:, 44:52], axis=0)).max(1) > 1e-6)[r - 1]; i1 = (np.abs(np.diff(x[:, 52:104], axis=0)).max(1) > 1e-6)[r - 1]
        ex[d].append(dict(i=i, e=e, qb=u[r, 4], qa=u[r, 54], p=P[i][r, 0] - P[i][r, 1], tr=tr, i1=i1, chs=ch[(ch >= r[0]) & (ch <= r[-1])] - e, lab=t))
for d, nm in ((1, 'up'), (-1, 'down')):
    fig, axs = plt.subplots(len(ex[d]), 1, figsize=(13, 2.3 * len(ex[d])), dpi=100, sharex=True); fig.patch.set_facecolor('#fcfcfb')
    for a, E in zip(np.atleast_1d(axs), ex[d]):
        xs = np.arange(-400, 30); a.set_facecolor('#fcfcfb')
        a.plot(xs, E['qb'], color='#2a78d6', lw=1.3, label='coda migliore bid'); a.plot(xs, E['qa'], color='#eb6834', lw=1.3, label='coda migliore ask')
        a2 = a.twinx(); a2.plot(xs, E['p'], color='#0b0b0b', lw=1.6, label='modello direzione'); a2.axhline(0, color='#b0aea6', lw=.6); a2.set_yticks([])
        a.vlines(xs[E['tr']], -5.2, -4.6, color='#1baf7a', lw=.8); a.vlines(xs[E['i1']], -5.9, -5.3, color='#6250d6', lw=.6)
        for c in E['chs']: a.axvline(c, color='#d81b60', lw=1, ls='--')
        a.set_ylim(-6, 5.5); a.set_title(f"seq {E['i']}  riga {E['e']}  etichetta {E['lab'].astype(int)}", fontsize=8, loc='left')
    np.atleast_1d(axs)[0].legend(fontsize=7, loc='upper left', ncol=2, frameon=False)
    np.atleast_1d(axs)[-1].set_xlabel('righe rispetto alla corsa (0 = primo cambio di prezzo; verde = trade i0, viola = attivita i1)')
    fig.suptitle(f'Corse {"in SU" if d > 0 else "in GIU"} dopo lunga calma: cosa si vedeva prima?'); fig.tight_layout(); fig.savefig(f'/workspace/cx/plots/png/run_examples_{nm}.png')
print({d: len(v) for d, v in ex.items()}, 'saved')
