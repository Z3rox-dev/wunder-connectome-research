"""Refit the post-nonlinear unmixing of one side's volume block (shared by i0 and i1) with two constraints:
(1) ordinary updates are 1-sparse (Laplace prior on increments), (2) at i0 quote changes the levels shift by one along a known depth chain.
usage: python pnlflow2.py bid|ask  [chain as comma list of component ids, best level first]"""
import numpy as np, torch, sys
from common import *
torch.manual_seed(0); dev = 'cuda'; side = sys.argv[1]
lo0, lo1 = (22, 74) if side == 'bid' else (33, 85); C = 11
chain = [int(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else None
X, Y = load('train'); sp = splits(); x = np.asarray(X[sp['fit'][:500]]).astype(np.float32)
def trans(lo, pc):
    z1 = x[:, 1:, lo:lo + C].reshape(-1, C); z0 = x[:, :-1, lo:lo + C].reshape(-1, C)
    pch = (x[:, 1:, pc[0]:pc[1]] != x[:, :-1, pc[0]:pc[1]]).any(-1).reshape(-1); ch = (z1 != z0).any(1); okc = (np.abs(z1).max(1) < 2.3) & (np.abs(z0).max(1) < 2.3)
    return z0, z1, pch, ch, okc
z0a, z1a, pcha, cha, oka = trans(lo0, (0, 22)); z0b, z1b, pchb, chb, okb = trans(lo1, (52, 74))
ka = cha & ~pcha & oka; kb = chb & ~pchb & okb
Z0 = torch.tensor(np.concatenate([z0a[ka], z0b[kb]])).to(dev); Z1 = torch.tensor(np.concatenate([z1a[ka], z1b[kb]])).to(dev)
sent = (x[:, 1:, 110] < -5).reshape(-1); ks = sent & oka; S0 = torch.tensor(z0a[ks]).to(dev); S1 = torch.tensor(z1a[ks]).to(dev)
del x; print('sparse transitions', len(Z0), 'shift transitions', len(S0), flush=True)
p = torch.randperm(len(Z0), device=dev); Z0, Z1 = Z0[p], Z1[p]; nt = 300000; T0, T1 = Z0[:nt], Z1[:nt]; Z0, Z1 = Z0[nt:], Z1[nt:]
p = torch.randperm(len(S0), device=dev); S0, S1 = S0[p], S1[p]; ST0, ST1 = S0[:100000], S1[:100000]; S0, S1 = S0[100000:], S1[100000:]
d = torch.load(sys.argv[4] if len(sys.argv) > 4 else f'runs/pnl_{lo0}_{lo0 + C}.pt'); K = d['K']; a, b = d['a'], d['b']
theta = d['theta'].clone().to(dev).requires_grad_(True); Wm = d['W'].clone().to(dev).requires_grad_(True)
gam = torch.zeros(C, device=dev, requires_grad=True); bet = torch.zeros(C, device=dev, requires_grad=True)      # per-component log-scale / offset to common level units
def g(z):
    sl = torch.nn.functional.softplus(theta) + 0.02; cum = torch.cat([torch.zeros(C, 1, device=dev), torch.cumsum(sl, 1)], 1) * (b - a) / K
    u = ((z - a) / (b - a) * K).clamp(0, K - 1e-4); i = u.floor().long(); fr = u - i; ar = torch.arange(C, device=dev)[None].expand_as(i)
    return cum[ar, i] + fr * sl[ar, i] * (b - a) / K, sl[ar, i]
def nll(za, zb):
    ga, sa = g(za); gb, _ = g(zb); ds = (ga - gb) @ Wm.T
    return ds.abs().sum(1).mean() - torch.linalg.slogdet(Wm)[1] - torch.log(sa).sum(1).mean(), ds
ci = torch.tensor(chain, device=dev) if chain else None
def shift(z0, z1):
    s0 = g(z0)[0] @ Wm.T; s1 = g(z1)[0] @ Wm.T
    with torch.no_grad(): mu = s0.mean(0); sd = s0.std(0) + 1e-6          # scale-free: standardise each component on the batch first
    v0 = ((s0 - mu) / sd * torch.exp(gam) + bet)[:, ci]; v1 = ((s1 - mu) / sd * torch.exp(gam) + bet)[:, ci]
    nrm = v0.abs().mean().detach() + 1e-6
    deeper = (v1[:, 1:] - v0[:, :-1]).abs().mean(1) / nrm; shallower = (v1[:, :-1] - v0[:, 1:]).abs().mean(1) / nrm; none = (v1[:, 1:] - v0[:, 1:]).abs().mean(1) / nrm
    L3 = torch.stack([deeper, shallower, none], 1); return -torch.logsumexp(-L3 / 0.1, 1).mean() * 0.1 + 0.01 * (gam ** 2).mean(), L3
def rep(tag):
    with torch.no_grad():
        l, ds = nll(T1, T0); e = ds ** 2; dom = e.max(1).values / e.sum(1); msg = f'{tag} nll {l.item():.3f} | 1-sparse: median dom {dom.median().item():.3f} frac>0.9 {(dom > 0.9).float().mean().item():.3f} frac>0.99 {(dom > 0.99).float().mean().item():.3f}'
        if chain:
            _, L3 = shift(ST0, ST1); k = L3.argmin(1); msg += f' | shift: best-type shares {np.round((torch.bincount(k, minlength=3).float() / len(k)).cpu().numpy(), 2)} mean residual of best {L3.min(1).values.mean().item():.3f}'
        print(msg, flush=True)
opt = torch.optim.Adam([theta, Wm, gam, bet], 2e-3); lam = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0; rep('init')
for it in range(1, 9001):
    j = torch.randint(0, len(Z0), (16384,), device=dev); l, _ = nll(Z1[j], Z0[j])
    if chain: j2 = torch.randint(0, len(S0), (8192,), device=dev); l = l + lam * shift(S0[j2], S1[j2])[0]
    opt.zero_grad(); l.backward(); opt.step()
    if it % 3000 == 0: rep(str(it))
torch.save(dict(theta=theta.detach().cpu(), W=Wm.detach().cpu(), cols=(lo0, lo0 + C), K=K, a=a, b=b, chain=chain, gam=gam.detach().cpu(), bet=bet.detach().cpu()), f'runs/pnl2_{side}.pt')
