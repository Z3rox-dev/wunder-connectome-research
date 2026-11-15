"""Readout contrasts on the dumped head outputs of the honest WL5 student (V2 scored rows): paired bootstrap over sequences of fixed, pre-declared alternatives against the default readout.
alternatives: z readout alone (w = 0) at T 1.0 / 1.1 / 1.2; default w at T 1.1; for r3 also inside the deployed pair (.55 WL5 + .45 WL4, WL4 predictions from PARTNER file).
breakdown: sequence halves, age cells, r3 sub-markets.   usage: ro2.py DUMPNAME [PARTNER=STW4T_s96]"""
import numpy as np, sys, torch
sys.path.insert(0, '/workspace/cx')
from fbm import RV, age_all, D, CLIP, CLU, PRED
torch.set_num_threads(16)
z = np.load(f'/dev/shm/lvl/{sys.argv[1]}.npz'); seq = z['seq']; row = z['row']; O = torch.from_numpy(z['out'].astype(np.float32)); spr = torch.from_numpy(z['spr']); H = int(z['hz']); NY, NZ = 15, 32; NT = NY + NZ
m1r = torch.from_numpy(z['m1r']); m0r = torch.from_numpy(z['m0r']); w15 = z['w15']; zg = torch.from_numpy(z['z_grid']); zu = z['z_units']; PART = sys.argv[2] if len(sys.argv) > 2 else 'STW4T_s96'
Y = np.load(D + 'valid_y.npy', mmap_mode='r'); AG = age_all(); P4 = np.load(PRED + PART + '.npy', mmap_mode='r'); us = np.unique(seq); y = np.zeros((len(seq), 2)); age = np.zeros(len(seq)); p4 = np.zeros((len(seq), 2))
for s in us: i = seq == s; y[i] = np.clip(np.asarray(Y[s]).astype(np.float64)[row[i]], -CLIP, CLIP); age[i] = np.asarray(AG[s])[row[i]]; p4[i] = np.clip(np.asarray(P4[s]).astype(np.float64)[row[i]], -CLIP, CLIP)
reg = RV[seq]; lgc = O[:, 2 + 2 * NT:2 + 2 * NT + H * 2 * NT].reshape(-1, H, 2, NT); gl = O[:, -H:]
def readout(idx, r, T=1.0):
    g = torch.softmax(gl[idx], -1)[:, :, None, None]; lc = lgc[idx]
    pr_y = (g * torch.softmax(lc[..., :NY] / T, -1)).sum(1); pr_z = (g * torch.softmax(lc[..., NY:] / T, -1)).sum(1)
    py = (pr_y * m1r[r][None]).sum(-1) / ((pr_y * m0r[r][None]).sum(-1) + 1e-4)
    yk = (float(zu[r]) * (zg[None, None, :] - spr[idx][:, None, None])).clamp(-CLIP, CLIP); pz = (pr_z * (yk.abs() * yk)).sum(-1) / ((pr_z * yk.abs()).sum(-1) + 1e-4)
    return py.numpy().astype(np.float64), pz.numpy().astype(np.float64)
def mom(p, yy, sidx, n, sub=None):
    out = np.zeros((n, 2, 6)); mk = np.ones(len(yy)) if sub is None else sub.astype(float)
    for k in (0, 1):
        w = np.abs(yy[:, k]) * mk; cols = [w, w * yy[:, k], w * p[:, k], w * yy[:, k] ** 2, w * p[:, k] ** 2, w * yy[:, k] * p[:, k]]
        for j, c in enumerate(cols): out[:, k, j] = np.bincount(sidx, weights=c, minlength=n)
    return out
def sc(Mm):
    r = []
    for k in (0, 1):
        s, sy, sp, syy, spp, syp = Mm[:, k].sum(0)
        if s <= 0: return float('nan')
        cov = syp / s - sy * sp / s ** 2; vy = syy / s - (sy / s) ** 2; vp_ = spp / s - (sp / s) ** 2; r.append(cov / np.sqrt(max(vy * vp_, 1e-30)))
    return float(np.mean(r))
for r in (2, 3):
    idx = np.flatnonzero(reg == r); yy = y[idx]; ur = np.unique(seq[idx]); sidx = np.searchsorted(ur, seq[idx]); n = len(ur); ag = age[idx]; clu = CLU[ur]; rs = np.random.RandomState(5); BI = [rs.randint(0, n, n) for _ in range(1000)]
    R = {T: readout(idx, r, T) for T in (1.0, 1.1, 1.2)}; wd = float(w15[r])
    alts = {'default (w %.2f, T 1)' % wd: wd * R[1.0][0] + (1 - wd) * R[1.0][1], 'z only, T 1.0': R[1.0][1], 'z only, T 1.1': R[1.1][1], 'z only, T 1.2': R[1.2][1], 'default w, T 1.1': wd * R[1.1][0] + (1 - wd) * R[1.1][1], 'w 0.2, T 1.0': .2 * R[1.0][0] + .8 * R[1.0][1]}
    base = list(alts)[0]
    subs = {'all': None, 'half A': (np.arange(n) % 2 == 0)[sidx], 'half B': (np.arange(n) % 2 == 1)[sidx], 'age < 20': ag < 20, '20-100': (ag >= 20) & (ag < 100), '100-300': (ag >= 100) & (ag < 300), '300-1k': (ag >= 300) & (ag < 1000), '>= 1k': ag >= 1000}
    if r == 3: subs.update({'c0': (clu == 0)[sidx], 'c1': (clu == 1)[sidx], 'c2': (clu == 2)[sidx], 'no c1': (clu != 1)[sidx]})
    print(f'\n== r{r}: {len(idx)} scored rows, {n} sequences.  difference to the default readout in 1e-4 (paired bootstrap sd; P>0)')
    print(f'{"":20s}' + ''.join(f'{k:>24s}' for k in list(alts)[1:]) + '      default')
    for sn, sub in subs.items():
        M0 = mom(alts[base], yy, sidx, n, sub); line = f'{sn:20s}'
        for k in list(alts)[1:]:
            M1 = mom(alts[k], yy, sidx, n, sub); d = np.array([sc(M1[i]) - sc(M0[i]) for i in BI]); d = d[np.isfinite(d)]; line += f'   {(sc(M1) - sc(M0)) * 1e4:+7.1f} ({d.std() * 1e4:5.1f}; {np.mean(d > 0):.2f})'
        print(line + f'   {sc(M0):.4f}')
    if r == 3:
        print('   inside the deployed pair .55 WL5 + .45 WL4 (WL4 with its own default readout):')
        M0 = mom(.55 * alts[base] + .45 * p4[idx], yy, sidx, n)
        for k in list(alts)[1:]:
            M1 = mom(.55 * alts[k] + .45 * p4[idx], yy, sidx, n); d = np.array([sc(M1[i]) - sc(M0[i]) for i in BI]); print(f'      {k:22s} pair {sc(M1):.4f} vs {sc(M0):.4f}: {(sc(M1) - sc(M0)) * 1e4:+6.1f}e-4 +- {d.std() * 1e4:.1f} (P>0 {np.mean(d > 0):.2f})')
