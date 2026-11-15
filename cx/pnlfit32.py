"""Post-nonlinear ICA refit on FLOAT32 parquet data with a finer monotone g (K knots), CPU.
s = W g(z); NLL = sum_j |ds_j| - log|det W| - sum_k log g_k'(z)  on transitions without an i0/i1 price change.
usage: python pnlfit32.py LO:HI PLO:PHI K NSEQ OUT   (e.g. 22:33 0:22 400 300 runs/pnl32_22_33.pt)
Reports single-component dominance on held-out transitions for the new fit and for the existing runs/pnl_LO_HI.pt."""
import numpy as np, torch, sys, time, pyarrow.parquet as pq
torch.manual_seed(0); torch.set_num_threads(8)
lo, hi = map(int, sys.argv[1].split(':')); plo, phi = map(int, sys.argv[2].split(':')); K = int(sys.argv[3]); NS = int(sys.argv[4]); OUT = sys.argv[5]
C = hi - lo; a, b = -2.7, 2.7
f = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/train.parquet'); names = f.schema_arrow.names
cols = [names[3 + j] for j in range(plo, phi)] + [names[3 + j] for j in range(lo, hi)]
ids = np.random.default_rng(0).choice(f.num_row_groups, NS, replace=False)
t0 = time.time(); Z1, Z0 = [], []
for i in ids:
    x = f.read_row_group(int(i), columns=cols).to_pandas().to_numpy(np.float32); p, z = x[:, :phi - plo], x[:, phi - plo:]
    k = (z[1:] != z[:-1]).any(1) & ~(p[1:] != p[:-1]).any(1); Z1.append(z[1:][k]); Z0.append(z[:-1][k])
Z1, Z0 = torch.tensor(np.concatenate(Z1)), torch.tensor(np.concatenate(Z0)); print('transitions', len(Z1), 'read %.0fs' % (time.time() - t0), flush=True)
nt = 200000; zt1, zt0, z1, z0 = Z1[:nt], Z0[:nt], Z1[nt:], Z0[nt:]
def make_g(theta, K):
    def g(z):
        sl = torch.nn.functional.softplus(theta) + 0.02; cum = torch.cat([torch.zeros(C, 1), torch.cumsum(sl, 1)], 1) * (b - a) / K
        u = ((z - a) / (b - a) * K).clamp(0, K - 1e-4); i = u.floor().long(); fr = u - i; ar = torch.arange(C)[None].expand_as(i)
        return cum[ar, i] + fr * sl[ar, i] * (b - a) / K, sl[ar, i]
    return g
def stats(g, W, tag):
    with torch.no_grad():
        ga, _ = g(zt1); gb, _ = g(zt0); ds = (ga - gb) @ W.T; e = ds ** 2; dom = e.max(1).values / e.sum(1)
        print(f'{tag:28s} dominance median {dom.median():.3f}  >0.9 {(dom > .9).float().mean():.3f}  >0.99 {(dom > .99).float().mean():.3f}  >0.999 {(dom > .999).float().mean():.3f}', flush=True)
old = torch.load(f'runs/pnl_{lo}_{hi}.pt'); stats(make_g(old['theta'].expand(C, old['K']).float(), old['K']), old['W'].float(), 'existing pnl (K=80, f16 fit)')
theta = torch.zeros(C, K, requires_grad=True); Wm = old['W'].float().clone().requires_grad_(True)
with torch.no_grad():                     # warm start: resample the old spline slopes onto the finer grid
    th_old = old['theta'].expand(C, old['K']).float(); idx = (torch.arange(K) * old['K'] // K); theta[:] = th_old[:, idx]
g = make_g(theta, K); opt = torch.optim.Adam([theta, Wm], 2e-3); stats(g, Wm.detach(), 'warm start')
for it in range(1, 12001):
    j = torch.randint(0, len(z1), (16384,)); ga, sa = g(z1[j]); gb, _ = g(z0[j]); ds = (ga - gb) @ Wm.T
    l = ds.abs().sum(1).mean() - torch.linalg.slogdet(Wm)[1] - torch.log(sa).sum(1).mean() + 1e-3 * (theta[:, 1:] - theta[:, :-1]).pow(2).sum()
    opt.zero_grad(); l.backward(); opt.step()
    if it % 3000 == 0: stats(g, Wm.detach(), f'iter {it} nll {l.item():.4f}')
mu_sd = {}
with torch.no_grad():
    s = g(zt1)[0] @ Wm.T; ds = (g(zt1)[0] - g(zt0)[0]) @ Wm.T
torch.save(dict(theta=theta.detach(), W=Wm.detach(), cols=(lo, hi), K=K, a=a, b=b, mu=s.mean(0), sd=s.std(0), dsd=ds.std(0)), OUT); print('saved', OUT)
