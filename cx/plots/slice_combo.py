"""Slice discovery, step 4: additive interpretable readout per regime x target:
   y ~ a + b p + sum_j [onehot bins(d_j)] + sum_j [onehot bins(d_j)] * p   (|y|-weighted ridge on the bin terms, lambda grid)
fit on one sequence half, apply on the other. Modes: 'base' (train-only 8xLE8T, V1<->V2) and 'prod' (RT52lite, 2-fold within V2).
argv: feats npz, mode, comma list of descriptors."""
import sys, os, numpy as np
FIX = os.environ.get('FIX', '0') == '1'
REGS = [int(v) for v in os.environ.get('REGS', '0,1,2,3').split(',')]
Z = np.load(sys.argv[1]); MODE = sys.argv[2]; DES = sys.argv[3].split(',')
names = list(Z['names']); y = np.clip(Z['y'], -2, 2).astype(np.float64)
reg = Z['reg'].astype(np.int64); seq = Z['seq'].astype(np.int64); cl = Z['cl']; half = Z['half'].astype(np.int64)
_F = Z['F']; Fd = {d: _F[:, names.index(d)].astype(np.float64) for d in (set(DES) | {'p0', 'p1'}) if d in names}; del _F
for d in DES:     # null control: random value per sequence (sequence-level noise descriptor)
    if d.startswith('NULL'): Fd[d] = np.random.RandomState(sum(map(ord, d))).rand(seq.max() + 1)[seq]
if MODE == 'base':
    p = np.clip(Z['p'], -2, 2).astype(np.float64)
else:
    keep = half == 1
    y, reg, seq, cl = y[keep], reg[keep], seq[keep], cl[keep]; Fd = {k: v[keep] for k, v in Fd.items()}
    src = os.environ.get('PROD', 'STLT_s96,STLT_s197').split(',')   # clean in-period models (train + V1x3), never saw V2
    p = np.clip(sum(np.load(f'/dev/shm/q_{q}.npz')['v'][seq, Z['row'][keep]].astype(np.float64) for q in src) / len(src), -2, 2)
    for t in range(2):
        if f'p{t}' in Fd: Fd[f'p{t}'] = p[:, t]
    if 'ap0' in Fd: Fd['ap0'] = np.abs(p[:, 0])
    if 'ap1' in Fd: Fd['ap1'] = np.abs(p[:, 1])
    rs = np.random.RandomState(int(os.environ.get('SPLIT', '7'))); fl = rs.rand(seq.max() + 1) < .5; half = fl[seq].astype(np.int64)
N = len(y); W = np.abs(y); H = [half == 0, half == 1]; NB = int(sys.argv[4]) if len(sys.argv) > 4 else 6

def wp(yy, pp, ww):
    s = ww.sum(); my = (ww * yy).sum() / s; mp = (ww * pp).sum() / s
    return (ww * (yy - my) * (pp - mp)).sum() / np.sqrt((ww * (yy - my) ** 2).sum() * (ww * (pp - mp) ** 2).sum())
def score(P, k, sub=None):
    k = k if sub is None else k & sub
    return np.mean([wp(y[k, t], P[k, t], W[k, t]) for t in range(2)])
def regscores(P, k): return np.array([score(P, k)] + [score(P, k, reg == g) for g in range(4)] + [score(P, k, (reg == 3) & (cl != 1))])
LAB = ['all', 'r0', 'r1', 'r2', 'r3', 'r3noc1']; fmt = lambda d: ' '.join(f'{l} {v:+.5f}' for l, v in zip(LAB, d))

def getv(d, k, t):
    if d == 'apOwn': return np.abs(p[k, t])          # |p| of the target being corrected
    if d == 'apOther': return np.abs(p[k, 1 - t])    # |p| of the other target
    if d == 'pOwn': return p[k, t]
    return Fd[d][k]
def design(k, g, t, edges):
    pp = p[k, t]; cols = [np.ones(k.sum()), pp]
    for d in DES:
        v = getv(d, k, t); e = edges[d]
        if d == 'spread': v = np.minimum(v, 4.)
        b = np.where(np.isfinite(v), np.searchsorted(e, np.nan_to_num(v, nan=0.), side='right'), len(e) + 1)
        for j in range(1, len(e) + 2):
            ind = (b == j).astype(np.float64); cols += [ind, ind * pp]
    return np.stack(cols, 1)

print(MODE, 'descriptors', DES, 'bins', NB, 'regimes with bins', REGS, 'split', os.environ.get('SPLIT', '7'), 'FIX(raw base)', FIX, flush=True)
LAMS = [1e-3, 1e-2, 1e-1, .3, 1.]
res = {l: [] for l in LAMS}; rawd = []
for h in range(2):
    P = {l: p.copy() for l in LAMS}; Pa = p.copy()
    for t in range(2):
        for g in range(4):
            kf = H[h] & (reg == g); ka = H[1 - h] & (reg == g)
            edges = {}
            for d in DES:
                v = getv(d, kf, t); v = v[np.isfinite(v)]
                edges[d] = np.array([1.5, 2.5, 3.5]) if d == 'spread' else np.unique(np.quantile(v, np.linspace(0, 1, NB + 1)[1:-1]))
            Af = design(kf, g, t, edges); Aa = design(ka, g, t, edges); w = W[kf, t]
            if g not in REGS: Af, Aa = Af[:, :2], Aa[:, :2]
            G = (Af * w[:, None]).T @ Af; bvec = (Af * w[:, None]).T @ y[kf, t]
            co0 = np.linalg.solve(G[:2, :2], bvec[:2]); Pa[ka, t] = Aa[:, :2] @ co0
            if FIX:      # keep raw p (a=0, b=1) and fit only the slice terms on y - p, ridge toward 0; regimes not in REGS stay raw
                if g not in REGS:
                    for l in LAMS: P[l][ka, t] = p[ka, t]
                    continue
                Bf, Ba = Af[:, 2:], Aa[:, 2:]; G2 = (Bf * w[:, None]).T @ Bf; b2 = (Bf * w[:, None]).T @ (y[kf, t] - p[kf, t])
                for l in LAMS:
                    R = np.diag(np.full(G2.shape[0], l * w.sum())); R[1::2, 1::2] *= (w * p[kf, t] ** 2).sum() / w.sum()
                    P[l][ka, t] = p[ka, t] + Ba @ np.linalg.solve(G2 + R + 1e-9 * np.eye(len(G2)), b2)
                continue
            for l in LAMS:
                R = np.diag(np.r_[0, 0, np.full(G.shape[0] - 2, l * w.sum())]); R[3::2, 3::2] *= (w * p[kf, t] ** 2).sum() / w.sum()
                co = np.linalg.solve(G + R + 1e-9 * np.eye(len(G)), bvec)
                P[l][ka, t] = Aa @ co
    b = regscores(Pa, H[1 - h]); rawd.append(b - regscores(p, H[1 - h]))
    for l in LAMS: res[l].append(regscores(P[l], H[1 - h]) - b); res[l][-1] = np.r_[res[l][-1], regscores(P[l], H[1 - h])[0] - regscores(p, H[1 - h])[0]]
for h in range(2): print(f'  fit half{h}: regime-affine vs raw {fmt(rawd[h])}')
for l in LAMS:
    print(f'  lambda {l:g}: fit h0->h1 {fmt(res[l][0])} | fit h1->h0 {fmt(res[l][1])} | mean all vs regaff {np.mean([r[0] for r in res[l]]):+.5f} vs raw {np.mean([r[-1] for r in res[l]]):+.5f}', flush=True)
