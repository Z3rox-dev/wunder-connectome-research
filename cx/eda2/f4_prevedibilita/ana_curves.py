"""Curves E[target | signal] for labels and for the model, per regime. Direction = (t0-t1)/2 (future price minus mid, ticks);
level = (t0+t1)/2 (= -spread/2 on touch rows; higher on runs)."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common_f4 import *
c = add_derived(load_valid()); u = c['unit']; reg = c['reg'].astype(int)
c['lage'] = np.log1p(c['age']); c['dep'] = c['bbdep'] - c['badep']
dy = (c['y0'] - c['y1']) / 2; dp = (c['p0'] - c['p1']) / 2 / u
ly = (c['y0'] + c['y1']) / 2; lp = (c['p0'] + c['p1']) / 2 / u
feats = [('imb', 'squilibrio code migliori (bb-ba)/(|bb|+|ba|+1)'), ('dep', 'svuotamento relativo dall\'ultimo cambio (bbdep-badep)'),
         ('mom10', 'spostamento del mid negli ultimi 10 cambi (tick)'), ('lastdir', 'direzione ultimo cambio del mid'),
         ('lage', 'log(1+righe dall\'ultimo cambio)'), ('ntr', 'righe con trade dall\'ultimo cambio')]
for tag, Yc, Pc, lab in (('direzione', dy, dp, '(t0-t1)/2 in tick'), ('livello', ly, lp, '(t0+t1)/2 in tick')):
    fig, ax = plt.subplots(4, 6, figsize=(26, 14))
    for g in range(4):
        s = reg == g
        for k, (f, fl) in enumerate(feats):
            a = ax[g, k]; x = c[f][s]
            vals = np.unique(x)
            if len(vals) <= 12: edges = (vals[1:] + vals[:-1]) / 2
            else: edges = np.unique(np.quantile(x, np.linspace(0, 1, 21)[1:-1]))
            b = np.digitize(x, edges); K = len(edges) + 1; n = np.bincount(b, None, K)
            mx = np.bincount(b, x, K) / np.maximum(n, 1); my = np.bincount(b, Yc[s], K) / np.maximum(n, 1); mp = np.bincount(b, Pc[s], K) / np.maximum(n, 1)
            ok = n > 200
            a.plot(mx[ok], my[ok], 'ko-', ms=3, label='etichetta'); a.plot(mx[ok], mp[ok], 'r.--', ms=3, label='modello')
            a.set_title(f'{UNITS[g]} | {fl[:38]}', fontsize=8); a.grid(alpha=.3)
            if k == 0: a.set_ylabel(lab)
            if g == 0 and k == 0: a.legend(fontsize=7)
    plt.tight_layout(); plt.savefig(f'curve_{tag}.png', dpi=70); plt.close()
# numbers: corr of each signal with direction (per regime, label vs model)
for g in range(4):
    s = reg == g
    print(f'regime {UNITS[g]}: ' + ' '.join(f'{f}: y {np.corrcoef(c[f][s], dy[s])[0, 1]:+.3f}/p {np.corrcoef(c[f][s], dp[s])[0, 1]:+.3f}' for f, _ in feats))
