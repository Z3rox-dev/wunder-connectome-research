import sys, numpy as np, torch
sys.path.insert(0, '/workspace/cx')
from common import *
from sklearn.cluster import KMeans
np.set_printoptions(linewidth=220, precision=2, suppress=True)
X, Y = load('train'); UT = np.load(D + 'train_unit.npy'); idx = np.flatnonzero(np.abs(UT - 0.657) < 0.03)[300:500]
um = Unmix([f'/workspace/cx/runs/pnl_{a}_{b}.pt' for a, b in ((22, 33), (33, 44))]); Bf, Af = [], []
for i in range(0, len(idx), 25):
    x = torch.from_numpy(np.asarray(X[idx[i:i + 25]], dtype=np.float32))
    with torch.no_grad(): s = um(x, x[:, 0]).view(x.shape[0], x.shape[1], 2, 4, 11)[:, :, :, 0]
    ev = (x[:, 1:, 110] < -5) & (x[:, 1:, 22:44].abs().amax(-1) < 2.3) & (x[:, :-1, 22:44].abs().amax(-1) < 2.3); Bf.append(s[:, :-1][ev].cpu().numpy()); Af.append(s[:, 1:][ev].cpu().numpy())
B = np.concatenate(Bf); A = np.concatenate(Af); print('eventi (senza colonne sature)', len(B))
for side, nm in enumerate(('bid', 'ask')):
    b, a = B[:, side], A[:, side]; lab = KMeans(6, n_init=5, random_state=1).fit_predict(a - b)
    for c in range(6):
        m = lab == c
        if m.mean() < 0.03: continue
        C = np.corrcoef(a[m].T, b[m].T)[:11, 11:]; print(f'--- {nm} cluster {c} ({m.mean():.2f}): per ogni componente DOPO j, le 2 PRIMA piu correlate')
        print('    ' + '  '.join(f'{j}<-{np.argsort(-C[j])[0]}({np.sort(C[j])[-1]:.2f}),{np.argsort(-C[j])[1]}({np.sort(C[j])[-2]:.2f})' for j in range(11)))
