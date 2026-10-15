"""Residual boosting again, large-tick regime only, but on DECODED (unmixed, level-ordered) volume components."""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import *
from scipy.signal import lfilter
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); P = np.load('/dev/shm/q_Q1.npz')['v']; sp = splits(); UV = np.load(D + 'valid_unit.npy')
um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44))]).cuda(); HL = (2, 5, 15, 50, 200)
def build(idx):
    F, Yy, Pp = [], [], []
    for i in range(0, len(idx), 16):
        ii = idx[i:i + 16]; x = torch.from_numpy(np.asarray(VX[ii], dtype=np.float32)).cuda()
        with torch.no_grad(): o = um(x, x[:, 0]).view(x.shape[0], x.shape[1], 2, 4, 11).cpu().numpy()
        xn = x.cpu().numpy(); m = np.asarray(VM[ii]).copy(); m[:, :99] = False
        for b in range(len(ii)):
            s = o[b, :, :, 0].reshape(-1, 22); ds = o[b, :, :, 1].reshape(-1, 22); ev = xn[b, :, 110] < -5
            feats = [s, ds, (s[:, 4] - s[:, 21])[:, None], (s[:, 4] + s[:, 21])[:, None], (s[:, 7] - s[:, 21])[:, None]]
            for h in HL:
                a = 1 - 0.5 ** (1 / h); feats.append(lfilter([a], [1, -(1 - a)], ds, axis=0).astype(np.float32)); feats.append(lfilter([a], [1, -(1 - a)], np.abs(ds[:, [4, 7, 10, 20, 21]]), axis=0).astype(np.float32)); feats.append(lfilter([a], [1, -(1 - a)], ev.astype(np.float32))[:, None].astype(np.float32))
            last = np.maximum.accumulate(np.where(ev, np.arange(len(s)), -1)); since = (np.arange(len(s)) - last).astype(np.float32)[:, None]
            lastv = s[np.maximum(last, 0)]                                         # book right after the last quote change
            p = P[ii[b]].astype(np.float32)
            Fb = np.concatenate(feats + [since, s - lastv, xn[b, :, 104:], xn[b, :, 44:52], p], 1)
            F.append(Fb[m[b]]); Yy.append(np.clip(np.asarray(VY[ii[b]]), -2, 2)[m[b]]); Pp.append(p[m[b]])
    return np.concatenate(F), np.concatenate(Yy), np.concatenate(Pp)
r3 = np.abs(UV - 0.657) < 0.03; a = sp['v1'][r3[sp['v1']]]; b = sp['v2'][r3[sp['v2']]]
Fa, Ya, Pa = build(a); Fb, Yb, Pb = build(b); print(Fa.shape, Fb.shape, flush=True)
def wc(y, p, w): my = (w * y).sum() / w.sum(); mp = (w * p).sum() / w.sum(); return (w * (y - my) * (p - mp)).sum() / np.sqrt((w * (y - my) ** 2).sum() * (w * (p - mp) ** 2).sum())
for t in (0, 1):
    w = np.abs(Ya[:, t]).astype(np.float64); yb = Yb[:, t].astype(np.float64); wb = np.abs(yb); base = wc(yb, np.clip(Pb[:, t], -2, 2).astype(np.float64), wb)
    h = HGB(max_iter=400, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=1.0).fit(Fa, Ya[:, t] - Pa[:, t], sample_weight=w + 0.05); r = h.predict(Fb)
    print(f't{t} (solo tick grande): GRU {base:.4f} -> + residuo GBM su feature decodificate ' + '  '.join(f'a={a_}: {wc(yb, np.clip(Pb[:, t] + a_ * r, -2, 2).astype(np.float64), wb):.4f}' for a_ in (0.25, 0.5, 1.0)), flush=True)
    h2 = HGB(max_iter=400, learning_rate=0.05, max_leaf_nodes=63, min_samples_leaf=200, l2_regularization=1.0).fit(Fa[:, :-2], Ya[:, t], sample_weight=w + 0.05)
    print(f'     GBM da solo, senza le previsioni della GRU: {wc(yb, np.clip(h2.predict(Fb[:, :-2]), -2, 2), wb):.4f}', flush=True)
