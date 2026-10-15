"""Large tick, quiet book (>50 rows since last quote change), scored rows: can any decoded feature separate UP / DOWN / B better than the model?"""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import *
from sklearn.metrics import roc_auc_score
from scipy.signal import lfilter
VX, VY = load('valid'); VM = np.load(D + 'valid_m.npy', mmap_mode='r'); UV = np.load(D + 'valid_unit.npy'); P = np.load('/dev/shm/v_BG6_tcn256.npy', mmap_mode='r')
um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44))])
F, K, PP = [], [], []
for g in np.flatnonzero(np.abs(UV - 0.657) < 0.03)[:250]:
    m = np.asarray(VM[g]).copy(); m[:99] = False; x = np.asarray(VX[g], dtype=np.float32); ev = x[:, 110] < -5
    last = np.maximum.accumulate(np.where(ev, np.arange(L), -10 ** 6)); q = m & ((np.arange(L) - last) > 50)
    if q.sum() == 0: continue
    with torch.no_grad(): s = um(torch.from_numpy(x[None]), torch.from_numpy(x[None, 0])).view(L, 2, 4, 11)[:, :, 0].numpy()
    b, a = s[:, 0, 4], s[:, 1, 10]; d = np.diff(x, axis=0, prepend=x[:1])
    tr = lfilter([0.05], [1, -0.95], (d[:, 44:52] != 0).any(1).astype(np.float32))
    db = lfilter([0.05], [1, -0.95], np.diff(b, prepend=b[0])); da = lfilter([0.05], [1, -0.95], np.diff(a, prepend=a[0]))
    F.append(np.c_[b, a, b - a, db, da, db - da, x[:, 110], x[:, 109], tr, np.arange(L) - last][q]); K.append(np.round(np.asarray(VY[g][:, 0]) / 0.657)[q]); PP.append(np.asarray(P[g][:, 0]).astype(np.float32)[q])
F = np.concatenate(F); k = np.concatenate(K); p = np.concatenate(PP); print('righe di quiete valutate', len(k), ' esiti: B', (k == -1).mean().round(3), 'DOWN', (k <= -3).mean().round(3), 'UP', (k > 0).mean().round(3), 'A(0)', (k == 0).mean().round(3))
names = ['coda migliore bid (comp 4)', 'coda migliore ask (comp 10)', 'differenza bid-ask', 'variazione recente coda bid', 'variazione recente coda ask', 'differenza variazioni', 'a6: tempo dal cambio', 'a5: tempo dallo scambio', 'scambi recenti', 'righe dal cambio']
for lab, ya, sel in (('UP contro (B o DOWN)', k > 0, k != 0), ('DOWN contro B', k <= -3, (k <= -3) | (k == -1))):
    au = lambda v: max(roc_auc_score(ya[sel], v[sel]), 1 - roc_auc_score(ya[sel], v[sel]))
    print(f'\n{lab}: AUC del modello {au(p):.3f}'); [print(f'   {n:32s} {au(F[:, j]):.3f}') for j, n in enumerate(names)]
