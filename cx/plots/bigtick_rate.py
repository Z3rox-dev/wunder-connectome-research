"""Large tick: pooled score by per-sequence quote-change rate bins, valid vs holdout (is the valid drop composition or a changed relation?)."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); sp = splits()
X, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = sp['hold']
UV = np.load(D + 'valid_unit.npy'); UT = np.load(D + 'train_unit.npy')
Pv = np.load('/dev/shm/q_ENS_UT3.npz')['v'].astype(np.float32); Ph = np.load('/dev/shm/q_ENS_UT3.npz')['h'].astype(np.float32); hpos = {s: i for i, s in enumerate(idh)}
def wp(y, p, w):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); out = []
    for k in range(2):
        ww = np.abs(y[:, k]) * w; s = ww.sum(); my, mp = (ww * y[:, k]).sum() / s, (ww * p[:, k]).sum() / s
        out.append((ww * (y[:, k] - my) * (p[:, k] - mp)).sum() / np.sqrt((ww * (y[:, k] - my) ** 2).sum() * (ww * (p[:, k] - mp) ** 2).sum()))
    return float(np.mean(out))
sets = {}
for tag, XX, YY, ids, mk, P in (('valid', VX, VY, np.flatnonzero(np.abs(UV - 0.657) < 0.03), lambda i: VM[i], lambda i: Pv[i]),
                                ('holdout', X, Y, np.array([s for s in idh if abs(UT[s] - 0.657) < 0.03]), lambda i: np.asarray(PM[i]).astype(np.float32), lambda i: Ph[hpos[i]])):
    rows = []
    for i in ids:
        x110 = np.asarray(XX[i][:, 110], np.float32); rows.append((float((x110 < -5).mean()), np.asarray(YY[i], np.float32), mk(i), P(i)))
    sets[tag] = rows
allr = np.array([r[0] for t in sets for r in sets[t]]); edges = np.percentile(allr, [25, 50, 75])
print('quote-change-rate bin edges (pooled quartiles):', np.round(edges, 3))
for tag, rows in sets.items():
    r = np.array([a[0] for a in rows]); b = np.digitize(r, edges); out = []
    for k in range(4):
        sel = [rows[j] for j in np.flatnonzero(b == k)]
        if len(sel) < 5: out.append(f'bin{k}: n {len(sel)}'); continue
        y = np.concatenate([s[1][99:] for s in sel]); w = np.concatenate([s[2][99:] for s in sel]); p = np.concatenate([s[3][99:] for s in sel])
        out.append(f'bin{k}: n {len(sel):3d} score {wp(y, p, w):.4f}')
    print(f'{tag:8s} ' + ' | '.join(out))
