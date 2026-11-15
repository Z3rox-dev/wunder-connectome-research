"""11-10: post-nonlinear unmixing of a volume block with the EXACT nonlinearity family of the data: the features are QuantileTransformer outputs with 100 quantiles,
so the raw mixed value is piecewise linear in p = Phi(z) with knots at k/99 (99 slopes per column, including the two ~100x compressed extreme bins).
Fit on float32 valid.parquet: increments g(z_t) - g(z_{t-1}) on rows where the block changes and the instrument's price block does not; whiten + rotate;
loss = mean L1/L2 ratio of the unmixed increment (1-sparse events).   Usage: python pnlq.py LO:HI [nseq_per_regime]   -> runs/pnlq_LO_HI.pt"""
import numpy as np, torch, sys, os, time, pyarrow.parquet as pq
sys.path.insert(0, '/workspace/cx'); sys.path.insert(0, '/workspace/wnn_connectome_starterpack')
from utils import FEATURE_COLUMNS
DEV = os.environ.get('DEV', 'cuda'); torch.manual_seed(0); rs = np.random.RandomState(0)
lo_c, hi_c = map(int, sys.argv[1].split(':')); C = hi_c - lo_c; TAG = os.environ.get('TAG', ''); NS = int(sys.argv[2]) if len(sys.argv) > 2 else 100
px = (0, 22) if lo_c < 52 else (52, 74)
pf = pq.ParquetFile('/workspace/wnn_connectome_starterpack/datasets/valid.parquet')
U = np.load('/workspace/cx/data/valid_unit.npy'); rv = np.argmin(np.abs(U[:, None] - np.array([.125, .241, .469, .657])[None]), 1)
cols = [FEATURE_COLUMNS[c] for c in list(range(lo_c, hi_c)) + list(range(*px))]
Z1 = []; Z0 = []; RG = []; t0 = time.time()
for reg in range(4):
    idx = np.flatnonzero(rv == reg); idx = np.sort(idx[rs.permutation(len(idx))[:NS]])
    for s in idx:
        t = pf.read_row_group(int(s), columns=cols); x = np.column_stack([t[c].to_numpy() for c in cols]).astype(np.float64)
        z = x[:, :C]; p = x[:, C:]; k = (z[1:] != z[:-1]).any(1) & ~(p[1:] != p[:-1]).any(1)
        Z1.append(z[1:][k]); Z0.append(z[:-1][k]); RG.append(np.full(k.sum(), reg, np.int8))
z1 = torch.tensor(np.concatenate(Z1)).to(DEV); z0 = torch.tensor(np.concatenate(Z0)).to(DEV); rg = torch.tensor(np.concatenate(RG)).to(DEV); n = len(z1)
print('events', n, 'per regime', np.bincount(np.concatenate(RG)), 'load s', round(time.time() - t0), flush=True)
KINK = 2.3225745319461946
p1 = (torch.special.ndtr(z1) * 99.0); p0 = (torch.special.ndtr(z0) * 99.0)           # float64, bin coordinate in [0, 99]
tail = ((z1.abs() > KINK) | (z0.abs() > KINK)).any(1)
perm = torch.randperm(n, device=DEV); nt = n // 10; te = perm[:nt]; tr = perm[nt:]
ar = torch.arange(C, device=DEV)
def g_of(theta, pc):
    sl = torch.nn.functional.softplus(theta) + 1e-4; cum = torch.cat([torch.zeros(C, 1, device=pc.device, dtype=sl.dtype), torch.cumsum(sl, 1)], 1)
    j = pc.floor().clamp(0, 98).long(); a = pc - j
    return cum[ar[None].expand_as(j), j] + a * sl[ar[None].expand_as(j), j]
LAM = float(os.environ.get('LAM', '0.05')); TAILF = float(os.environ.get('TAILF', '30'))
old = torch.load(f'/workspace/cx/runs/pnl_{lo_c}_{hi_c}.pt'); Ko = old['K']; slo = torch.nn.functional.softplus(old['theta'].expand(C, Ko)).double() + 0.02
cumo = torch.cat([torch.zeros(C, 1, dtype=torch.float64), torch.cumsum(slo, 1)], 1) * (old['b'] - old['a']) / Ko
def g_old(z):       # z (99+1 knots,) -> (C, 100)
    u = ((z - old['a']) / (old['b'] - old['a']) * Ko).clamp(0, Ko - 1e-4); j = u.floor().long(); fr = u - j
    return cumo[:, j] + fr[None] * slo[:, j] * (old['b'] - old['a']) / Ko
zk = torch.special.ndtri(torch.arange(1, 99, dtype=torch.float64) / 99.0)                       # inner knots k/99, k = 1..98
gk = g_old(zk); sl0 = gk[:, 1:] - gk[:, :-1]                                                    # body bins 1..97
sl0 = torch.cat([sl0[:, :1] * TAILF, sl0, sl0[:, -1:] * TAILF], 1).clamp_min(1e-3)              # extreme bins: TAILF x the neighbour
sl0 = sl0 / sl0.median(1, keepdim=True).values
theta = (sl0 + torch.log(-torch.expm1(-sl0))).to(DEV).clone().requires_grad_(True)             # softplus^-1 (stable)
A = torch.zeros(C, C, device=DEV, dtype=torch.float64, requires_grad=True)                     # skew param -> rotation (initialised below from the old W)
def smooth_pen(theta):
    ls = torch.log(torch.nn.functional.softplus(theta) + 1e-4); d2 = ls[:, 2:98] - 2 * ls[:, 1:97] + ls[:, 0:96]      # second differences over the body bins only (bins 1..97); extreme bins free
    return d2.pow(2).mean()
def unmix(idx, stats=None):
    d = g_of(theta, p1[idx]) - g_of(theta, p0[idx])
    sd = d.pow(2).mean(0, keepdim=True).sqrt() + 1e-12 if stats is None else stats[0]; d = d / sd
    if stats is None:
        w = 1.0 / (d.pow(2).sum(1, keepdim=True) + 1e-12)                  # direction covariance (each event weight 1/|d|^2): robust to the heavy tail of event sizes
        cov = (d * w).T @ d / len(d); e, v = torch.linalg.eigh(cov); Wh = v @ torch.diag(e.clamp_min(1e-9).rsqrt()) @ v.T
    else: Wh = stats[1]
    R = torch.matrix_exp(A - A.T); return d @ Wh @ R.T, (sd, Wh)
def report(tag):
    with torch.no_grad():
        _, st = unmix(tr[:2000000]); s, _ = unmix(te, st); e = s * s; dom = e.max(1).values / e.sum(1)
        line = f'{tag} dom median {dom.median().item():.4f} mean {dom.mean().item():.4f} >.9 {(dom > .9).double().mean().item():.3f} >.99 {(dom > .99).double().mean().item():.3f} | tail events ({tail[te].double().mean().item():.3f}): median {dom[tail[te]].median().item():.4f} >.99 {(dom[tail[te]] > .99).double().mean().item():.3f} | no-tail: median {dom[~tail[te]].median().item():.4f}'
        line += ' | by regime median ' + ' '.join(f'{dom[rg[te] == r].median().item():.3f}' for r in range(4))
        print(line, flush=True); return st
with torch.no_grad():          # rotation init: R0 = polar factor of W_old expressed in the whitened basis of the initial g
    import scipy.linalg
    d_ = g_of(theta, p1[tr[:500000]]) - g_of(theta, p0[tr[:500000]]); sd_ = d_.pow(2).mean(0, keepdim=True).sqrt(); d_ = d_ / sd_
    w_ = 1.0 / (d_.pow(2).sum(1, keepdim=True) + 1e-12); cov_ = (d_ * w_).T @ d_ / len(d_); e_, v_ = torch.linalg.eigh(cov_); Wh_ = v_ @ torch.diag(e_.clamp_min(1e-9).rsqrt()) @ v_.T
    M_ = (old['W'].double().to(DEV) * sd_) @ torch.linalg.inv(Wh_)            # s_old = d_raw @ W_old.T = d_ @ (W_old*sd).T ;  want R with d_ @ Wh @ R.T ~ row-scaled s_old
    M_ = M_ / M_.norm(dim=1, keepdim=True); U_, S_, Vt_ = torch.linalg.svd(M_); R0 = U_ @ Vt_
    if torch.linalg.det(R0) < 0: R0[0] = -R0[0]
    L_ = torch.tensor(np.real(scipy.linalg.logm(R0.cpu().numpy())), dtype=torch.float64, device=DEV); A.copy_(L_ / 2)
print('init:', end=' '); report('')
opt = torch.optim.Adam([theta, A], float(os.environ.get('LR', '0.005'))); NIT = int(os.environ.get('NIT', '8000')); sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, NIT, 0.002)
for it in range(NIT + 1):
    j = tr[torch.randint(0, len(tr), (65536,), device=DEV)]; s, _ = unmix(j)
    loss = (s.abs().sum(1) / (s.pow(2).sum(1).sqrt() + 1e-12)).mean() + LAM * smooth_pen(theta); opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    if it % 1000 == 0: print(it, f'loss {loss.item():.4f}', end=' '); st = report('')
with torch.no_grad():
    sd, Wh = st; R = torch.matrix_exp(A - A.T); W = (R @ Wh.T) / sd                     # s = (g(z1) - g(z0)) @ W.T   with W (C, C)
    s_all = (g_of(theta, p1[te]) - g_of(theta, p0[te])) @ W.T; lev = g_of(theta, p1[te]) @ W.T
    # orient each component so that its level is mostly positive (queue sizes), and scale so that the median |increment| is 1
    sgn = torch.sign(lev.median(0).values); sgn[sgn == 0] = 1; W = W * sgn[:, None]
    s_all = s_all * sgn; lev = lev * sgn; e = s_all * s_all; am = e.argmax(1); dom = e.max(1).values / e.sum(1)
    unit = torch.stack([s_all[(am == k) & (dom > .99), k].abs().median() if ((am == k) & (dom > .99)).sum() > 10 else s_all[:, k].abs().median() for k in range(C)])
    W = W / unit[:, None]; lev = lev / unit; s_all = s_all / unit
    out = dict(theta=theta.detach().cpu(), W=W.cpu(), cols=(lo_c, hi_c), pgrid=1, mu=lev.median(0).values.cpu(), sd=(lev.quantile(.75, 0) - lev.quantile(.25, 0)).clamp_min(1e-6).cpu(), dsd=torch.ones(C, dtype=torch.float64))
    torch.save(out, f'/workspace/cx/runs/pnlq_{lo_c}_{hi_c}.pt')
    sl_ = (torch.nn.functional.softplus(theta) + 1e-4).cpu().numpy(); Wn = (W / W.abs().max(1, keepdim=True).values).abs().cpu().numpy()
    print('extreme/neighbour slope ratio per column: bottom', np.round(sl_[:, 0] / sl_[:, 1], 1), 'top', np.round(sl_[:, 98] / sl_[:, 97], 1)); print('body slope max/min per column', np.round(sl_[:, 1:98].max(1) / sl_[:, 1:98].min(1), 1))
    print('W density: mean number of entries >0.2 of the row max: %.1f of %d' % ((Wn > .2).sum(1).mean(), C))
    print('saved; level quantiles (1,25,50,75,99%) per component in median-increment units:'); print(np.round(torch.quantile(lev, torch.tensor([.01, .25, .5, .75, .99], device=DEV, dtype=torch.float64), 0).cpu().numpy(), 1))
    print('dominant-component share:', np.round(torch.bincount(am, minlength=C).double().div(len(am)).cpu().numpy(), 3))
    k = int(torch.bincount(am[dom > .99], minlength=C).argmax()); v = s_all[(am == k) & (dom > .99), k].abs(); print(f'increment sizes of the most active component {k} (dominance>.99), in median units: quantiles', np.round(torch.quantile(v, torch.tensor([.05, .25, .5, .75, .95], device=DEV, dtype=torch.float64)).cpu().numpy(), 3), 'frac within 2% of an integer multiple:', ((v - v.round()).abs() < .02).double().mean().item())
