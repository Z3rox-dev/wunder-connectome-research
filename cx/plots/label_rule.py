"""Large tick: is the label class of a row determined by the type of the NEXT i0 quote-change event(s)?"""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import *
from sklearn.cluster import KMeans
np.set_printoptions(linewidth=220, precision=3, suppress=True)
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); UV = np.load(D + 'valid_unit.npy'); idx = np.flatnonzero(np.abs(UV - 0.657) < 0.03)[:160]
um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44))]).cuda()
EV = []; rows = []
for i in range(0, len(idx), 20):
    ii = idx[i:i + 20]; x = torch.from_numpy(np.asarray(VX[ii], dtype=np.float32)).cuda()
    with torch.no_grad(): s = um(x, x[:, 0]).view(x.shape[0], x.shape[1], 2, 4, 11)[:, :, :, 0].cpu().numpy()
    xn = x.cpu().numpy(); y = np.round(np.asarray(VY[ii]) / 0.657).astype(int); m = np.asarray(VM[ii]).copy(); m[:, :99] = False
    for b in range(len(ii)):
        ev = np.flatnonzero(xn[b, 1:, 110] < -5) + 1
        EV.append(np.c_[np.full(len(ev), i + b), ev, (s[b, ev] - s[b, ev - 1]).reshape(len(ev), 22)])
        nxt = np.searchsorted(ev, np.arange(L), side='right')            # index of the first event strictly after row t
        r = np.flatnonzero(m[b]); rows.append(np.c_[np.full(len(r), i + b), r, nxt[r], y[b, r, 0], y[b, r, 1]])
EV = np.concatenate(EV); R = np.concatenate(rows).astype(int)
kb = KMeans(4, n_init=3, random_state=0).fit(EV[:, 2:13]); ka = KMeans(4, n_init=3, random_state=0).fit(EV[:, 13:24])
typ = kb.labels_ * 4 + ka.labels_; print('tipi di evento (cluster bid x cluster ask), frequenze:'); print((np.bincount(typ, minlength=16) / len(typ)).reshape(4, 4))
off = np.r_[0, np.cumsum(np.bincount(EV[:, 0].astype(int), minlength=len(idx)))]; cnt = np.diff(off)
ok = R[:, 2] + 2 < cnt[R[:, 0]]; R = R[ok]; e1 = typ[off[R[:, 0]] + R[:, 2]]; e2 = typ[off[R[:, 0]] + R[:, 2] + 1]
cls = np.select([R[:, 3] == 0, R[:, 3] == -1, R[:, 3] <= -3, R[:, 3] > 0], [0, 1, 2, 3], 4); names = ['A(0,-1)', 'B(-1,0)', 'DOWN', 'UP']
print('\nP(classe | tipo del PROSSIMO evento): righe = tipo evento, colonne =', names)
for t in np.argsort(-np.bincount(e1, minlength=16))[:8]:
    k = e1 == t; print(f'  tipo {t:2d} ({k.mean():.3f})', np.bincount(cls[k], minlength=5)[:4] / k.sum())
print('\nP(classe | tipi dei PROSSIMI DUE eventi), le 14 coppie piu frequenti:')
pair = e1 * 16 + e2
for t in np.argsort(-np.bincount(pair, minlength=256))[:14]:
    k = pair == t; print(f'  ({t // 16:2d},{t % 16:2d}) ({k.mean():.3f})', np.bincount(cls[k], minlength=5)[:4] / k.sum())
