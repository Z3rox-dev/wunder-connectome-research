import numpy as np, sys
sys.path.insert(0, '/workspace/cx/eda2/f4_prevedibilita'); from common_f4 import wp1
c = dict(np.load('rows_big.npz')); u = .657
y0, y1 = c['y0'] * u, c['y1'] * u; p0, p1 = c['p0'], c['p1']; st = c['st']; cl = c['cl']
def wp(sel): return .5 * (wp1(y0[sel], p0[sel]) + wp1(y1[sel], p1[sel]))
W = np.abs(np.clip(y0, -2, 2)) + np.abs(np.clip(y1, -2, 2))
print('tick grande tutte le righe valutate WP %.4f' % wp(np.ones(len(y0), bool)))
print('\n== WP per stato causale (finestra precedente) x cluster di sequenza ==')
print('            ' + '  '.join(f'seq c{k}        ' for k in range(3)) + '  tutte')
for s in (-1, 0, 1, 2):
    r = []
    for k in range(3):
        m = (st == s) & (cl == k); r.append(f'{wp(m):.4f} ({W[m].sum() / W.sum() * 100:4.1f}%)' if m.sum() > 1000 else '   -          ')
    m = st == s; print(f'stato {s:2d}    ' + '  '.join(r) + f'  {wp(m):.4f} ({W[m].sum() / W.sum() * 100:4.1f}%)')
d = (c['y0'] - c['y1']) / 2  # direction in ticks (up positive)
pd = (p0 - p1) / 2 / u
print('\n== Relazioni per stato causale: pendenze OLS pesate di direzione (y0-y1)/2 [tick] ==')
for s in (0, 1, 2):
    m = st == s; w = W[m]
    def slope(x):
        x = x[m]; yy = d[m]; xm = (w * x).sum() / w.sum(); ym = (w * yy).sum() / w.sum()
        return (w * (x - xm) * (yy - ym)).sum() / (w * (x - xm) ** 2).sum(), (w * (x - xm) * (yy - ym)).sum() / np.sqrt((w * (x - xm) ** 2).sum() * (w * (yy - ym) ** 2).sum())
    out = {n: slope(c[n]) for n in ('imb', 'lastdir', 'mom10', 'i1act')}
    out['pred'] = slope(pd)
    print(f'stato {s}: ' + '  '.join(f'{n} b={b:+.3f} r={r:+.3f}' for n, (b, r) in out.items()))
print('\n== quota tocchi (peso) e WP tocco/corsa per stato ==')
for s in (0, 1, 2):
    m = st == s; t = c['touch'].astype(bool)
    print(f'stato {s}: peso tocchi {W[m & t].sum() / W[m].sum():.3f}  WP tocchi {wp(m & t):.3f}  WP corse {wp(m & ~t):.3f}')
