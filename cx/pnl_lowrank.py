"""Post-nonlinear LOW-RANK unmixing of a price block: per-column monotone g_c (piecewise linear, as in pnl) chosen so that the
row-to-row increments of g(z) live in a k-dim subspace. Saves runs/plr_{lo}_{hi}.pt with theta, K, a, b, cols, U (k x C basis), mu, sd, dsd.
usage: python pnl_lowrank.py lo hi k"""
import sys, numpy as np, torch
from common import *
torch.manual_seed(0); dev = 'cuda'; lo, hi, k = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); C = hi - lo
X, Y = load('train'); sp = splits(); x = np.asarray(X[sp['fit'][:400], :, lo:hi]).astype(np.float32)
z1 = x[:, 1:].reshape(-1, C); z0 = x[:, :-1].reshape(-1, C); ch = (z1 != z0).any(1)
Z0 = torch.tensor(z0[ch]).to(dev); Z1 = torch.tensor(z1[ch]).to(dev); print('changed transitions', len(Z0), flush=True)
K, a, b = 80, -2.7, 2.7
theta = torch.zeros(C, K, device=dev, requires_grad=True)
def g(z):
    sl = torch.nn.functional.softplus(theta) + 0.02; cum = torch.cat([torch.zeros(C, 1, device=dev), torch.cumsum(sl, 1)], 1) * (b - a) / K
    u = ((z - a) / (b - a) * K).clamp(0, K - 1e-4); i = u.floor().long(); fr = u - i; ar = torch.arange(C, device=dev)[None].expand_as(i)
    return cum[ar, i] + fr * sl[ar, i] * (b - a) / K
def resid(idx):
    d = g(Z1[idx]) - g(Z0[idx]); d = d / (d.std(0, keepdim=True) + 1e-6)          # per-column scale-free increments
    ev = torch.linalg.eigvalsh(d.T @ d / len(d)); return 1 - ev[-k:].sum() / ev.sum()
opt = torch.optim.Adam([theta], 0.03)
with torch.no_grad(): r0 = resid(torch.arange(min(len(Z0), 400000), device=dev)).item()
for it in range(1500):
    idx = torch.randint(0, len(Z0), (100000,), device=dev); l = resid(idx); opt.zero_grad(); l.backward(); opt.step()
    if it % 300 == 0: print(it, 'residual share outside top-k', round(l.item(), 4), flush=True)
with torch.no_grad():
    ii = torch.arange(min(len(Z0), 400000), device=dev); r1 = resid(ii).item()
    d = g(Z1[ii]) - g(Z0[ii]); sd_ = d.std(0); dn = d / sd_; w, V = torch.linalg.eigh(dn.T @ dn / len(dn)); U = (V[:, -k:] / sd_[:, None]).T.contiguous()   # k x C, applied to g(z)
    allz = torch.tensor(x.reshape(-1, C)[::7]).to(dev); s = g(allz) @ U.T; ds = (g(Z1[ii]) - g(Z0[ii])) @ U.T
print(f'residual share outside top-{k}: raw-linear start {r0:.4f} -> fitted {r1:.4f}')
torch.save(dict(theta=theta.detach().cpu(), K=K, a=a, b=b, cols=(lo, hi), U=U.cpu(), mu=s.mean(0).cpu(), sd=s.std(0).cpu(), dsd=ds.std(0).cpu()), f'runs/plr_{lo}_{hi}.pt'); print('saved')
