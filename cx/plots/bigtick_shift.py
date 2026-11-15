"""Why is the large-tick regime harder in valid than in train-holdout? Compare (valid vs holdout, large tick, scored/weighted rows):
saturation of i0 volume columns (|v| >= 2.3), label distribution in ticks, event rate (a6 sentinel), time since quote change, and model score by saturation."""
import sys, numpy as np
sys.path.insert(0, '/workspace/cx'); from common import *
VX, VY = load('valid'); VM = np.asarray(np.load(D + 'valid_m.npy', mmap_mode='r')[:]).astype(np.float32); sp = splits()
X, Y = load('train'); PM = np.load(D + 'train_pm.npy', mmap_mode='r'); idh = sp['hold']
UV = np.load(D + 'valid_unit.npy'); UT = np.load(D + 'train_unit.npy')
Pv = np.load('/dev/shm/q_ENS_UT3.npz')['v'].astype(np.float32); Ph = np.load('/dev/shm/q_ENS_UT3.npz')['h'].astype(np.float32)
hpos = {s: i for i, s in enumerate(idh)}
def wp(y, p, w):
    y = np.clip(y, -2, 2); p = np.clip(p, -2, 2); out = []
    for k in range(2):
        ww = np.abs(y[:, k]) * w; s = ww.sum(); my, mp = (ww * y[:, k]).sum() / s, (ww * p[:, k]).sum() / s
        out.append((ww * (y[:, k] - my) * (p[:, k] - mp)).sum() / np.sqrt((ww * (y[:, k] - my) ** 2).sum() * (ww * (p[:, k] - mp) ** 2).sum()))
    return float(np.mean(out))
rng = np.random.default_rng(0)
for tag, XX, YY, ids, mk, P in (('valid', VX, VY, np.flatnonzero(np.abs(UV - 0.657) < 0.03), lambda i: VM[i], lambda i: Pv[i]),
                                ('holdout', X, Y, np.array([s for s in idh if abs(UT[s] - 0.657) < 0.03]), lambda i: np.asarray(PM[i]).astype(np.float32), lambda i: Ph[hpos[i]])):
    ids = rng.choice(ids, min(len(ids), 190), replace=False); sat_all, w_all, y_all, p_all, ev, tq, vl = [], [], [], [], [], [], []
    for i in ids:
        x = np.asarray(XX[i], np.float32); y = np.asarray(YY[i], np.float32); w = mk(i); p = P(i)
        sel = (w > 0.05) & (np.arange(L) >= 99)
        sat = (np.abs(x[:, 22:44]) >= 2.3).any(1)
        sat_all.append(sat[sel]); w_all.append(w[sel]); y_all.append(y[sel]); p_all.append(p[sel]); ev.append((x[:, 110] < -5).mean()); tq.append(np.median(x[sel, 110][x[sel, 110] > -5]) if (x[sel, 110] > -5).any() else np.nan); vl.append(np.abs(x[:, 22:44]).mean())
    sat, w, y, p = np.concatenate(sat_all), np.concatenate(w_all), np.concatenate(y_all), np.concatenate(p_all)
    ticks = np.round(np.clip(y[:, 0], -2, 2) / 0.657).astype(int); ww = w * np.abs(np.clip(y[:, 0], -2, 2))
    dist = {k: float(ww[ticks == k].sum() / ww.sum()) for k in (-3, -1, 1, 2, 3)}
    print(f'== {tag} large tick ({len(ids)} seqs): score {wp(y, p, w):.4f} | weighted saturated share {np.sum(w * sat) / np.sum(w):.3f} | score sat {wp(y[sat], p[sat], w[sat]):.4f} unsat {wp(y[~sat], p[~sat], w[~sat]):.4f}')
    print(f'   quote-change rate per row {np.mean(ev):.3f} | median a6 (log time since quote change) {np.nanmedian(tq):.2f} | mean |vol col| {np.mean(vl):.3f}')
    print(f'   t0 metric-weight share by ticks: ' + ' '.join(f'{k:+d}:{v:.3f}' for k, v in dist.items()), flush=True)
