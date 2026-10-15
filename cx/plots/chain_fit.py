"""Score candidate depth chains for one side by how well level shifts at i0 quote changes are explained (W, g fixed; per-component scale/offset fitted)."""
import sys, numpy as np, torch, itertools
sys.path.insert(0, '/workspace/cx')
from common import *
dev = 'cuda'; side = sys.argv[1]; lo = 22 if side == 'bid' else 33
X, Y = load('train'); UT = np.load(D + 'train_unit.npy'); idx = np.flatnonzero(np.abs(UT - 0.657) < 0.03)[:200]
um = Unmix([f'/workspace/cx/runs/pnl_{lo}_{lo + 11}.pt']).to(dev); S0, S1 = [], []
for i in range(0, len(idx), 25):
    x = torch.from_numpy(np.asarray(X[idx[i:i + 25]], dtype=np.float32)).to(dev)
    with torch.no_grad(): s = um(x, x[:, 0]).view(x.shape[0], x.shape[1], 4, 11)[:, :, 0]
    ev = (x[:, 1:, 110] < -5) & (x[:, 1:, lo:lo + 11].abs().amax(-1) < 2.3) & (x[:, :-1, lo:lo + 11].abs().amax(-1) < 2.3); S0.append(s[:, :-1][ev]); S1.append(s[:, 1:][ev])
S0 = torch.cat(S0); S1 = torch.cat(S1); mu = S0.mean(0); sd = S0.std(0); S0 = (S0 - mu) / sd; S1 = (S1 - mu) / sd; print('eventi', len(S0))
def fit(chain, steps=400):
    ci = torch.tensor(chain, device=dev); gam = torch.zeros(11, device=dev, requires_grad=True); bet = torch.zeros(11, device=dev, requires_grad=True); opt = torch.optim.Adam([gam, bet], 3e-2)
    for it in range(steps):
        j = torch.randint(0, len(S0), (65536,), device=dev); v0 = (S0[j] * torch.exp(gam) + bet)[:, ci]; v1 = (S1[j] * torch.exp(gam) + bet)[:, ci]; nrm = v0.abs().mean().detach()
        L3 = torch.stack([(v1[:, 1:] - v0[:, :-1]).abs().mean(1), (v1[:, :-1] - v0[:, 1:]).abs().mean(1), (v1[:, 1:] - v0[:, 1:]).abs().mean(1)], 1) / nrm
        l = L3.min(1).values.mean() + 0.01 * (gam ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
    k = L3.argmin(1); return L3.min(1).values.mean().item(), np.round((torch.bincount(k, minlength=3).float() / len(k)).cpu().numpy(), 2)
for c in sys.argv[2:]:
    ch = [int(v) for v in c.split(',')]; r, sh = fit(ch); print(f'catena {c}: residuo {r:.4f}  tipi (piu profondo, meno profondo, fermo) {sh}', flush=True)
