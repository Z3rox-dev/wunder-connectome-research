"""How are r3 sequences routed by the state classifier (fit vs V1), stage by stage: held-out train pieces and V2.  Also in-sample sanity levels of package runs on hold."""
import numpy as np, sys
sys.path.insert(0, '/workspace/cx')
import fx_hj, fbm
from common import splits
from sklearn.linear_model import LogisticRegression
Z = np.load('/dev/shm/fx_period3_r3.npz'); FT, FV, it, iv, NS = Z['FT'], Z['FV'], Z['it'], Z['iv'], Z['NS']
sp = splits(); fit = set(sp['fit'].tolist()); v1 = set(sp['v1'].tolist()); a = np.array([i in fit for i in it]); b = np.array([i in v1 for i in iv])
hold = set(int(x) for x in fx_hj.HOLD[fx_hj.RH == 3]); h = np.array([int(i) in hold for i in it]); v2 = set(int(x) for x in fbm.V2); c = np.array([int(i) in v2 for i in iv])
print('r3 sequences: fit', a.sum(), 'hold', h.sum(), 'V1', b.sum(), 'V2', c.sum())
for k in range(len(NS)):
    X = np.concatenate([FT[k][a], FV[k][b]]); y = np.concatenate([np.zeros(a.sum()), np.ones(b.sum())]); mu = X.mean(0); sd = X.std(0) + 1e-6
    m = LogisticRegression(C=0.03, class_weight='balanced', max_iter=5000).fit((X - mu) / sd, y)
    ph = m.predict_proba((FT[k][h] - mu) / sd)[:, 1]; pv = m.predict_proba((FV[k][c] - mu) / sd)[:, 1]
    print(f'stage {int(NS[k]):5d} rows: hold pieces routed train-like {np.mean(ph < .5):.3f} | V2 sequences routed valid-like {np.mean(pv >= .5):.3f}')
yb, wb, _ = fx_hj.base()
def lvl(name, reg):
    P = np.load('/workspace/pred_hold/' + name + '.npy', mmap_mode='r'); S = np.zeros((2, 6))
    for j in np.where(fx_hj.RH == reg)[0]:
        p = np.clip(np.asarray(P[j], np.float32), -2, 2)
        for k in (0, 1):
            w_ = np.abs(yb[j][:, k]).astype(np.float64) * wb[j]; pp = p[:, k].astype(np.float64); y_ = yb[j][:, k].astype(np.float64); S[k] += [w_.sum(), (w_ * pp).sum(), (w_ * y_).sum(), (w_ * pp * pp).sum(), (w_ * y_ * y_).sum(), (w_ * pp * y_).sum()]
    r = []
    for k in (0, 1):
        s, sp_, sy, spp, syy, spy = S[k]; cov = spy / s - sp_ * sy / s ** 2; r.append(cov / np.sqrt((spp / s - (sp_ / s) ** 2) * (syy / s - (sy / s) ** 2)))
    return float(np.mean(r))
for n in sys.argv[1:]:
    print(n, 'hold in-sample sanity levels (production nets saw these pieces):', ' '.join(f'r{r} {lvl(n, r):.4f}' for r in range(4)))
