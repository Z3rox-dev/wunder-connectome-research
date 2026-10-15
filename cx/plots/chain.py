"""Derive the depth order of unmixed volume components on each side from level-shift events (large-tick sequences)."""
import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import *
from sklearn.cluster import KMeans
np.set_printoptions(linewidth=220, precision=2, suppress=True)
X, Y = load('train'); UT = np.load(D + 'train_unit.npy'); idx = np.flatnonzero(np.abs(UT - 0.657) < 0.03)[:300]
um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44))]).cuda(); Bf, Af = [], []; upd = np.zeros((2, 11))
for i in range(0, len(idx), 25):
    x = torch.from_numpy(np.asarray(X[idx[i:i + 25]], dtype=np.float32)).cuda()
    with torch.no_grad(): o = um(x, x[:, 0]).view(x.shape[0], x.shape[1], 2, 4, 11)
    ev = (x[:, 1:, 110] < -5); s = o[:, :, :, 0]; Bf.append(s[:, :-1][ev].cpu().numpy()); Af.append(s[:, 1:][ev].cpu().numpy())
    upd += (o[:, 1:, :, 2].abs() * (~ev)[..., None, None]).sum((0, 1)).cpu().numpy()
B = np.concatenate(Bf); A = np.concatenate(Af); upd /= upd.sum(1, keepdims=True); res = {}
for side, nm in enumerate(('bid', 'ask')):
    b, a = B[:, side], A[:, side]; km = KMeans(4, n_init=5, random_state=1).fit((a - b)[:300000]); lab = km.predict(a - b)
    print(f'--- {nm}: quota aggiornamenti (righe senza evento) per componente', upd[side])
    mats = []
    for c in range(4):
        m = lab == c; C = np.corrcoef(a[m].T, b[m].T)[:11, 11:]          # C[j,i] = corr(after_j, before_i)
        moved = [(int(C[j].argmax()), j, C[j].max()) for j in range(11) if C[j].argmax() != j and C[j].max() > 0.8]
        print(f'  cluster {c} ({m.mean():.2f}) spostamenti prima->dopo (corr>0.8):', ' '.join(f'{i}->{j}' for i, j, _ in moved), '| fermi:', [j for j in range(11) if C[j].argmax() == j and C[j].max() > 0.8]); mats.append((m.mean(), moved))
    res[nm] = mats
