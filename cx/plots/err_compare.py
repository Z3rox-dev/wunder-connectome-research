"""Per-segment score of A4 (G5_gru256) vs A13 (MG8_d192L2_e14) on scored valid rows: where did the gain come from, where is error left."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx')
from common import *
from scipy.signal import lfilter
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); UV = np.load(D + 'valid_unit.npy')
reg = np.argmin(np.abs(UV[:, None] - np.array((0.125, 0.241, 0.469, 0.657))[None]), 1)
M = {'A4': np.load('/dev/shm/v_G5_gru256.npy', mmap_mode='r'), 'A13': np.load('/dev/shm/v_MG8_d192L2_e14.npy', mmap_mode='r')}
cols = {k: [] for k in ['y0', 'y1', 'reg', 'since', 'act', 'pos'] + [f'{n}{t}' for n in M for t in (0, 1)]}
for g in range(1873):
    m = np.asarray(VM[g]).copy(); m[:99] = False
    if not m.any(): continue
    x = np.asarray(VX[g], dtype=np.float32); d = np.diff(x, axis=0, prepend=x[:1])
    ev = x[:, 110] < -5; last = np.maximum.accumulate(np.where(ev, np.arange(L), -1000000)); since = np.arange(L) - last
    ch = (d[:, 0:44] != 0).any(1).astype(np.float32); act = lfilter(np.ones(50), [1], ch); y = np.clip(np.asarray(VY[g]), -2, 2)
    for k, v in (('y0', y[:, 0]), ('y1', y[:, 1]), ('reg', np.full(L, reg[g])), ('since', since), ('act', act), ('pos', np.arange(L))): cols[k].append(v[m])
    for n, P in M.items():
        p = np.clip(np.asarray(P[g]).astype(np.float32), -2, 2); cols[f'{n}0'].append(p[m, 0]); cols[f'{n}1'].append(p[m, 1])
C = {k: np.concatenate(v) for k, v in cols.items()}
def wp(y, p):
    w = np.abs(y); my = (w * y).sum() / w.sum(); mp = (w * p).sum() / w.sum()
    return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum() + 1e-12)
segs = [('TUTTO', lambda: np.ones(len(C['y0']), bool))]
for r_, nm in enumerate(('tick 0.125', 'tick 0.241', 'tick 0.469', 'tick grande')): segs.append((nm, lambda r_=r_: C['reg'] == r_))
for lo, hi in ((0, 1), (1, 11), (11, 51), (51, 201), (201, 10 ** 9)):
    segs.append((f'tick grande, {lo}-{hi - 1 if hi < 10 ** 9 else "oltre"} righe dal cambio', lambda lo=lo, hi=hi: (C['reg'] == 3) & (C['since'] >= lo) & (C['since'] < hi)))
    segs.append((f'altri tick,  {lo}-{hi - 1 if hi < 10 ** 9 else "oltre"} righe dal cambio', lambda lo=lo, hi=hi: (C['reg'] != 3) & (C['since'] >= lo) & (C['since'] < hi)))
segs.append(('inizio sequenza (<1000 righe)', lambda: C['pos'] < 1000)); segs.append(('resto sequenza', lambda: C['pos'] >= 1000))
W = (np.abs(C['y0']).sum() + np.abs(C['y1']).sum())
print(f'{"segmento":42s} {"peso":>6s} | {"A4":>6s} {"A13":>6s} {"diff":>7s}   (media dei due target)')
for name, fn in segs:
    k = fn(); wk = (np.abs(C['y0'][k]).sum() + np.abs(C['y1'][k]).sum()) / W
    s = {n: np.mean([wp(C[f'y{t}'][k], C[f'{n}{t}'][k]) for t in (0, 1)]) for n in M}
    print(f'{name:42s} {wk:6.1%} | {s["A4"]:.4f} {s["A13"]:.4f} {s["A13"] - s["A4"]:+.4f}')
