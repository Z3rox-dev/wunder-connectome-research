"""Large-tick anatomy, valid vs holdout (ENS_UT3 predictions): label structure, direction / magnitude predictability, and score by time since quote change."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); sp = splits()
X, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = sp['hold']
UV = np.load(D + 'valid_unit.npy'); UT = np.load(D + 'train_unit.npy')
E = np.load('/dev/shm/q_ENS_UT3.npz'); Pv, Ph = E['v'].astype(np.float32), E['h'].astype(np.float32); hpos = {s: i for i, s in enumerate(idh)}
def auc(score, lab, w):
    o = np.argsort(score); s, l, w = score[o], lab[o], w[o]; pos = w * l; neg = w * (1 - l)
    cneg = np.cumsum(neg); return float((pos * (cneg - neg / 2)).sum() / (pos.sum() * neg.sum()))
def wp(y, p, w):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); out = []
    for k in range(2):
        ww = np.abs(y[:, k]) * w; s = ww.sum(); my, mp = (ww * y[:, k]).sum() / s, (ww * p[:, k]).sum() / s
        out.append((ww * (y[:, k] - my) * (p[:, k] - mp)).sum() / np.sqrt((ww * (y[:, k] - my) ** 2).sum() * (ww * (p[:, k] - mp) ** 2).sum()))
    return float(np.mean(out))
for tag, XX, YY, ids, mk, P in (('valid', VX, VY, np.flatnonzero(np.abs(UV - 0.657) < 0.03), lambda i: VM[i], lambda i: Pv[i]),
                                ('holdout', X, Y, np.array([s for s in idh if abs(UT[s] - 0.657) < 0.03]), lambda i: np.asarray(PM[i]).astype(np.float32), lambda i: Ph[hpos[i]])):
    ys, ps, ws, a6 = [], [], [], []
    for i in ids:
        x6 = np.asarray(XX[i][:, 110], np.float32); y = np.asarray(YY[i], np.float32); w = mk(i); p = P(i); sel = (w > 0.05) & (np.arange(L) >= 99)
        ys.append(y[sel]); ps.append(p[sel]); ws.append(w[sel]); a6.append(x6[sel])
    y, p, w, a6 = np.concatenate(ys), np.concatenate(ps), np.concatenate(ws), np.concatenate(a6)
    t0, t1 = np.round(np.clip(y[:, 0], -2, 2) / 0.657).astype(int), np.round(np.clip(y[:, 1], -2, 2) / 0.657).astype(int)
    mw = w * (np.abs(np.clip(y[:, 0], -2, 2)) + np.abs(np.clip(y[:, 1], -2, 2)))
    pairs = {}
    for a, b in zip(t0, t1): pairs[(a, b)] = pairs.get((a, b), 0) + 1
    top = sorted(pairs.items(), key=lambda kv: -kv[1])[:6]; n = len(t0)
    up = (t0 > 0).astype(float); dn = (t1 > 0).astype(float); mv = (up + dn) > 0
    d_auc = auc((p[:, 0] - p[:, 1])[mv], up[mv], mw[mv])
    big0 = (t0 <= -3).astype(float); neg0 = t0 < 0; m_auc = auc(-p[neg0, 0], big0[neg0], w[neg0])
    print(f'== {tag} large tick: rows {n}  score {wp(y, p, w):.4f}')
    print('   most frequent (t0,t1) in ticks: ' + ', '.join(f'{k}:{v / n:.3f}' for k, v in top))
    print(f'   P(a move: t0>0 or t1>0) {mv.mean():.3f} | direction AUC (up vs down among moves, metric-weighted) {d_auc:.3f} | big loss (-3) vs small (-1) AUC for t0 {m_auc:.3f}')
    for lo, hi, nm in ((-99, -5, 'quote-change row'), (-5, 0.0, 'just after (a6<0)'), (0.0, 1.0, 'a6 0..1'), (1.0, 2.0, 'a6 1..2'), (2.0, 99, 'a6>2 (quiet)')):
        s = (a6 >= lo) & (a6 < hi)
        if s.sum() > 500: print(f'   {nm:20s} share {s.mean():.3f}  score {wp(y[s], p[s], w[s]):.4f}')
