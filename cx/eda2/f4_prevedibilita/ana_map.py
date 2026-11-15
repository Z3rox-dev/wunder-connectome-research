"""Weight map + calibration + signal curves on valid scored rows (model = mean of 8 train-only LE8T, fully out of sample on valid)."""
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from common_f4 import *
c = add_derived(load_valid()); N = len(c['y0'])
u = c['unit']; Y0, Y1 = c['y0'] * u, c['y1'] * u; P0, P1 = c['p0'], c['p1']
print('rows', N, 'global WP model', round(wp(c, P0, P1), 5))
# ---------- weight map ----------
w0, w1 = np.abs(np.clip(Y0, -2, 2)), np.abs(np.clip(Y1, -2, 2)); W = w0 + w1
def cov_contrib(y, p):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); w = np.abs(y); s = w.sum(); my = (w * y).sum() / s; mp = (w * p).sum() / s
    den = np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum())
    return w * (y - my) * (p - mp) / den     # sums to WP
C = .5 * (cov_contrib(Y0, P0) + cov_contrib(Y1, P1))
age = c['age']; ab = np.digitize(age, [1, 11, 61, 201, 1001])   # 0: age0, 1:1-10, 2: 11-60, 3: 61-200, 4: 201-1000, 5: >1000
ablab = ['0', '1-10', '11-60', '61-200', '201-1000', '>1000']
reg = c['reg'].astype(int); cl = c['cl']; touch = c['touch']
cell = np.where(reg < 3, reg, 3 + np.clip(cl, 0, 2))   # 0..2 small ticks, 3/4/5 = large tick c0/c1/c2 (cl -1 never for r3?)
print('cl of r3 rows', np.unique(cl[reg == 3], return_counts=True))
cname = ['r0 .125', 'r1 .241', 'r2 .469', 'r3 c0', 'r3 c1', 'r3 c2']
lines = ['| cella | peso % | contributo al punteggio % | WP nella cella | tocco: peso % / WP | corsa: peso % / WP |', '|---|---|---|---|---|---|']
tot = C.sum()
for k in range(6):
    s = cell == k
    t = s & touch; r = s & ~touch
    lines.append(f'| {cname[k]} | {100 * W[s].sum() / W.sum():.1f} | {100 * C[s].sum() / tot:.1f} | {wp(c, P0, P1, s):.3f} | {100 * W[t].sum() / W.sum():.1f} / {wp(c, P0, P1, t):.3f} | {100 * W[r].sum() / W.sum():.1f} / {wp(c, P0, P1, r):.3f} |')
lines += ['', '| cella × età dall\'ultimo cambio di quota | ' + ' | '.join(ablab) + ' |', '|---|' + '---|' * 6]
for k in range(6):
    row = []
    for a in range(6):
        s = (cell == k) & (ab == a)
        row.append(f'{100 * W[s].sum() / W.sum():.1f}% / {wp(c, P0, P1, s):.2f}' if s.sum() > 2000 else '-')
    lines.append(f'| {cname[k]} | ' + ' | '.join(row) + ' |')
open('weight_map.md', 'w').write('\n'.join(lines) + '\n'); print('\n'.join(lines))
# ---------- calibration ----------
fig, ax = plt.subplots(2, 4, figsize=(18, 8))
for g in range(4):
    s = reg == g
    for j, (Y, P) in enumerate(((Y0, P0), (Y1, P1))):
        a = ax[j, g]; ps = P[s]; ys = Y[s]
        q = np.quantile(ps, np.linspace(0, 1, 41)); b = np.clip(np.digitize(ps, q[1:-1]), 0, 39)
        for lab, sel, col in (('tutte', np.ones(s.sum(), bool), 'k'), ('tocco', touch[s], 'tab:blue'), ('corsa', ~touch[s], 'tab:red')):
            mp = np.bincount(b[sel], ps[sel], 40) / np.maximum(np.bincount(b[sel], None, 40), 1)
            my = np.bincount(b[sel], ys[sel], 40) / np.maximum(np.bincount(b[sel], None, 40), 1)
            fr = np.bincount(b[sel], None, 40) / np.bincount(b, None, 40)
            if lab == 'tutte': a.plot(mp, my, 'o-', color=col, ms=3, label='E[y|p]')
            else: a.plot(mp, fr * 0 + np.bincount(b[sel], ys[sel], 40) / np.maximum(np.bincount(b, None, 40), 1), '.-', color=col, ms=2, alpha=.7, label=f'contributo {lab}')
        lo, hi = np.quantile(ps, [.01, .99]); a.plot([lo, hi], [lo, hi], 'g--', lw=1); a.set_title(f'regime {UNITS[g]} t{j}'); a.legend(fontsize=7); a.grid(alpha=.3)
plt.tight_layout(); plt.savefig('calibrazione.png', dpi=80)
# slopes: weighted regression of y on p per regime/target (calibration slope in metric weights)
for g in range(4):
    s = reg == g; out = []
    for Y, P in ((Y0, P0), (Y1, P1)):
        y = np.clip(Y[s], -2, 2); p = np.clip(P[s], -2, 2); w = np.abs(y)
        A = np.c_[np.ones(s.sum()), p]; beta = np.linalg.solve((A * w[:, None]).T @ A, (A * w[:, None]).T @ y); out.append(beta)
    print(f'calibration regime {g}: t0 a {out[0][0]:+.3f} b {out[0][1]:.3f} | t1 a {out[1][0]:+.3f} b {out[1][1]:.3f}')
# touch/run: model mean prediction and y mean per regime
for g in range(4):
    s = reg == g
    print(f'regime {g}: touch share rows {touch[s].mean():.3f} weight {W[s & touch].sum() / W[s].sum():.3f} | mean y0 touch {c["y0"][s & touch].mean():+.2f} run {c["y0"][s & ~touch].mean():+.2f} | p0/unit touch {(P0 / u)[s & touch].mean():+.2f} run {(P0 / u)[s & ~touch].mean():+.2f} | AUC-ish corr(p0+p1, run) {np.corrcoef(P0[s] + P1[s], (~touch[s]).astype(float))[0, 1]:.3f}')
np.save('cellid.npy', cell.astype(np.int8))
