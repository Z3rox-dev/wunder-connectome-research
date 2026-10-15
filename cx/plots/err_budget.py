"""Where is the prediction failing? For each segment of scored rows: share of metric weight, share of the residual error
(after the best global affine fit of predictions to targets, i.e. what limits the weighted Pearson), and the segment's own score."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import *
from scipy.signal import lfilter
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); UV = np.load(D + 'valid_unit.npy')
P = np.load('/dev/shm/v_BG6_tcn256.npy', mmap_mode='r'); reg = np.argmin(np.abs(UV[:, None] - np.array((0.125, 0.241, 0.469, 0.657))[None]), 1)
cols = {k: [] for k in ('y0', 'y1', 'p0', 'p1', 'reg', 'since', 'act', 'pos', 'flick', 'unit')}
for g in range(1873):
    m = np.asarray(VM[g]).copy(); m[:99] = False
    if not m.any(): continue
    x = np.asarray(VX[g], dtype=np.float32); d = np.diff(x, axis=0, prepend=x[:1])
    ev = x[:, 110] < -5; last = np.maximum.accumulate(np.where(ev, np.arange(L), -1000000)); since = np.arange(L) - last
    ch = (d[:, 0:44] != 0).any(1).astype(np.float32); act = lfilter(np.ones(50), [1], ch); pch = (d[:, 0:22] != 0).any(1).astype(np.float32); fl = lfilter(np.ones(16) / 16, [1], pch)
    y = np.clip(np.asarray(VY[g]), -2, 2); p = np.clip(np.asarray(P[g]).astype(np.float32), -2, 2)
    for k, v in (('y0', y[:, 0]), ('y1', y[:, 1]), ('p0', p[:, 0]), ('p1', p[:, 1]), ('reg', np.full(L, reg[g])), ('since', since), ('act', act), ('pos', np.arange(L)), ('flick', fl), ('unit', np.full(L, UV[g]))):
        cols[k].append(v[m])
C = {k: np.concatenate(v) for k, v in cols.items()}; N = len(C['y0']); print('righe valutate', N)
def budget(t):
    y = C[f'y{t}'].astype(np.float64); p = C[f'p{t}'].astype(np.float64); w = np.abs(y)
    mw = lambda a: (w * a).sum() / w.sum(); yc = y - mw(y); pc = p - mw(p); a = (w * yc * pc).sum() / (w * pc * pc).sum(); r = yc - a * pc
    rho = (w * yc * pc).sum() / np.sqrt((w * yc * yc).sum() * (w * pc * pc).sum()); return y, p, w, r, rho
segs = []
def seg(name, mask_fn): segs.append((name, mask_fn))
for r_, nm in enumerate(('tick piccolo 0.125', 'tick 0.241', 'tick 0.469', 'tick grande 0.657')): seg(f'regime: {nm}', lambda y, r_=r_: C['reg'] == r_)
for lo, hi, nm in ((0, 0.5, '|y| < 0.5'), (0.5, 1.0, '|y| 0.5-1'), (1.0, 1.9, '|y| 1-1.9'), (1.9, 3, '|y| >= 1.9 (al limite)')): seg(f'grandezza del movimento: {nm}', lambda y, lo=lo, hi=hi: (np.abs(y) >= lo) & (np.abs(y) < hi))
for lo, hi in ((0, 1), (1, 3), (3, 11), (11, 51), (51, 10 ** 9)): seg(f'righe dall ultimo cambio di quotazione: {lo}-{hi - 1 if hi < 10 ** 9 else "oltre"}', lambda y, lo=lo, hi=hi: (C['since'] >= lo) & (C['since'] < hi))
q = np.quantile(C['act'], [0.33, 0.66])
for lo, hi, nm in ((-1, q[0], 'bassa'), (q[0], q[1], 'media'), (q[1], 1e9, 'alta')): seg(f'attivita del book (ultime 50 righe): {nm}', lambda y, lo=lo, hi=hi: (C['act'] > lo) & (C['act'] <= hi))
seg('quotazioni che oscillano (flicker)', lambda y: C['flick'] > 0.45); seg('inizio sequenza (prime 1000 righe)', lambda y: C['pos'] < 1000)
for t in (0, 1):
    y, p, w, r, rho = budget(t); E = (w * r * r).sum(); W = w.sum()
    print(f'\n=== t{t}: score {rho:.4f}.  Colonne: quota del peso | quota dell errore residuo | rapporto errore/peso | score del segmento')
    for name, fn in segs:
        k = fn(y); 
        if k.sum() < 100: continue
        yk, pk, wk = y[k], p[k], w[k]; my = (wk * yk).sum() / wk.sum(); mp = (wk * pk).sum() / wk.sum()
        rk = (wk * (yk - my) * (pk - mp)).sum() / np.sqrt((wk * (yk - my) ** 2).sum() * (wk * (pk - mp) ** 2).sum() + 1e-12)
        print(f'  {name:55s} {w[k].sum() / W:6.1%} {(w[k] * r[k] ** 2).sum() / E:6.1%}  {((w[k] * r[k] ** 2).sum() / E) / (w[k].sum() / W):5.2f}  {rk:.3f}')
    if t == 0:
        k3 = C['reg'] == 3; kk = np.round(y / 0.657); print('  -- solo tick grande, per esito vero:')
        for nm, mk in (('B (-1 tick: nessun movimento)', k3 & (kk == -1)), ('DOWN (-3: perdita grande)', k3 & (kk <= -3)), ('UP (guadagno)', k3 & (kk > 0))):
            print(f'  {nm:55s} {w[mk].sum() / W:6.1%} {(w[mk] * r[mk] ** 2).sum() / E:6.1%}  {((w[mk] * r[mk] ** 2).sum() / E) / (w[mk].sum() / W):5.2f}   previsione media {p[mk].mean():+.2f} (vero {y[mk].mean():+.2f})')
np.savez('/dev/shm/err_budget.npz', **C)
