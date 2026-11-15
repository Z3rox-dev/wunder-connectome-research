"""Independent check of cx/mirror.py MirrorT on TRAIN fp16: mirror rows, decode original and mirrored with independent decoders (volumes runs/qtd_v4.pt; prices qpx_v2; dp qdp),
expect: vol bid' = vol ask, vol ask' = vol bid (ranks 1..10); price bid' = ask with echo negated, ask' = bid with echo negated; dp' = (-m2, -m3, -m0, -m1).
Only rows where both decodes are near-integer (dev < .1) are compared; rows with volume columns in the extreme bins reported separately."""
import numpy as np, sys, torch
from scipy.special import ndtr
sys.path.insert(0, '/workspace/cx'); from mirror import MirrorT
KN = np.arange(100.0); UN = np.array([.125, .241, .469, .657])
v4 = torch.load('/workspace/cx/runs/qtd_v4.pt', weights_only=False); L = v4['L'].numpy(); AV = v4['A'].numpy(); C0 = v4['c0'].numpy(); RK = v4['rank'].numpy(); SG = v4['sign'].numpy()
QV = np.stack([np.concatenate([[0], np.cumsum(np.exp(L[r]))]) + C0[r] for r in range(4)])
px = torch.load('/workspace/cx/runs/qpx_v2.pt', weights_only=False); QP = np.asarray(px['q']); AP = [np.asarray(px['A0']), np.asarray(px['A1'])]; NW = float(px['nw'])
dp = torch.load('/workspace/cx/runs/qdp.pt', weights_only=False); QD = np.asarray(dp['q']); QQ = np.asarray(dp['Q'])
def vol(Z, r, b): P = ndtr(Z) * 99; n = np.interp(P, KN, QV[r]) @ AV[b]; sd = b % 2; v = SG[sd][RK[sd]][None] * n[:, RK[sd]]; return v, ((P < 1) | (P > 98)).any(1)
def prc(Z, r, sd): return (np.interp(ndtr(Z) * 99, KN, QP[r]) / NW) @ AP[sd].T
def dpd(Z, r): return np.interp(ndtr(Z) * 99, KN, QD[r]) @ QQ
def near(x, t=.1): return (np.abs(x - np.round(x)) < t).all(1)
X = np.load('/workspace/cx/data/train_x.npy', mmap_mode='r'); un = np.load('/workspace/cx/data/train_unit.npy'); rg = np.argmin(np.abs(un[:, None] - UN[None]), 1); MT = MirrorT(sys.argv[1] if len(sys.argv) > 1 else '/workspace/cx/runs/mirror_tabs_v4.pt')
for r in range(4):
    idx = np.flatnonzero(rg == r); idx = idx[np.linspace(0, len(idx) - 1, 20).astype(int)]; st = {k: [0, 0] for k in ('vol body', 'vol tail', 'price', 'dp')}
    for s in idx:
        x = np.asarray(X[s, ::4], np.float32); y = MT(torch.from_numpy(x)[None], torch.tensor([r]))[0].numpy().astype(np.float64); x = x.astype(np.float64)
        for lo, bb in ((22, 0), (74, 2)):
            vb, tb = vol(x[:, lo:lo + 11], r, bb); va, ta = vol(x[:, lo + 11:lo + 22], r, bb + 1); vb2, tb2 = vol(y[:, lo:lo + 11], r, bb); va2, ta2 = vol(y[:, lo + 11:lo + 22], r, bb + 1)
            ok = near(vb) & near(va) & near(vb2) & near(va2); eq = (np.round(vb2) == np.round(va)).all(1) & (np.round(va2) == np.round(vb)).all(1); tail = tb | ta | tb2 | ta2
            for k, m in (('vol body', ok & ~tail), ('vol tail', ok & tail)): st[k][0] += eq[m].sum(); st[k][1] += m.sum()
        for lo in (0, 52):
            mb, ma = prc(x[:, lo:lo + 11], r, 0), prc(x[:, lo + 11:lo + 22], r, 1); mb2, ma2 = prc(y[:, lo:lo + 11], r, 0), prc(y[:, lo + 11:lo + 22], r, 1); fl = np.array([-1.0] + [1.0] * 10)
            ok = near(mb) & near(ma) & near(mb2) & near(ma2); eq = (np.round(mb2) == np.round(ma) * fl).all(1) & (np.round(ma2) == np.round(mb) * fl).all(1); st['price'][0] += eq[ok].sum(); st['price'][1] += ok.sum()
            m = dpd(x[:, lo + 44:lo + 48], r); m2 = dpd(y[:, lo + 44:lo + 48], r); ok = near(m) & near(m2); eq = (np.round(m2) == np.round(np.stack([-m[:, 2], -m[:, 3], -m[:, 0], -m[:, 1]], 1))).all(1)
            st['dp'][0] += eq[ok].sum(); st['dp'][1] += ok.sum()
    print(f'train r{r} (20 seq): ' + ' | '.join(f'{k}: exact {v[0] / max(v[1], 1):.4f} on {v[1]} comparable rows' for k, v in st.items()), flush=True)
