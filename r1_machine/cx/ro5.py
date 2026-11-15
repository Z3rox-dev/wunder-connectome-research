"""r0: which y/z readout mix should the WL5 partner use inside the age gate?  honest WL5 student (dump on V2 scored rows of r0) + honest minGRU pair run through the kernel (HON5s_k).
gated mix as deployed: share m of WL5 = 0.5 up to 100 rows since the last i0 quote change, linear to 0 at 300.  score on r0 for a constant w, by age cell, paired bootstrap for the best candidates."""
import numpy as np, sys, torch
sys.path.insert(0, '/workspace/cx')
from fbm import RV, age_all, D, CLIP, PRED
torch.set_num_threads(16)
z = np.load('/dev/shm/lvl/dumpW5T_r0.npz'); seq = z['seq']; row = z['row']; O = torch.from_numpy(z['out'].astype(np.float32)); spr = torch.from_numpy(z['spr']); H = int(z['hz']); NY, NZ = 15, 32; NT = NY + NZ
m1r = torch.from_numpy(z['m1r']); m0r = torch.from_numpy(z['m0r']); w15 = z['w15']; zg = torch.from_numpy(z['z_grid']); zu = z['z_units']; r = 0
Y = np.load(D + 'valid_y.npy', mmap_mode='r'); AG = age_all(); PM = np.load(PRED + 'HON5s_k.npy', mmap_mode='r'); us = np.unique(seq); yy = np.zeros((len(seq), 2)); age = np.zeros(len(seq)); pm = np.zeros((len(seq), 2))
for s in us: i = seq == s; yy[i] = np.clip(np.asarray(Y[s]).astype(np.float64)[row[i]], -CLIP, CLIP); a = np.asarray(AG[s])[row[i]]; age[i] = np.where(a == 99999, row[i], a); pm[i] = np.clip(np.asarray(PM[s]).astype(np.float64)[row[i]], -CLIP, CLIP)
lgc = O[:, 2 + 2 * NT:2 + 2 * NT + H * 2 * NT].reshape(-1, H, 2, NT); gl = O[:, -H:]
g = torch.softmax(gl, -1)[:, :, None, None]; pr_y = (g * torch.softmax(lgc[..., :NY], -1)).sum(1); pr_z = (g * torch.softmax(lgc[..., NY:], -1)).sum(1)
py = ((pr_y * m1r[r][None]).sum(-1) / ((pr_y * m0r[r][None]).sum(-1) + 1e-4)).numpy().astype(np.float64)
yk = (float(zu[r]) * (zg[None, None, :] - spr[:, None, None])).clamp(-CLIP, CLIP); pz = ((pr_z * (yk.abs() * yk)).sum(-1) / ((pr_z * yk.abs()).sum(-1) + 1e-4)).numpy().astype(np.float64)
print('check: dumped p vs w15*py+(1-w15)*pz max diff', float(np.abs(O[:, :2].numpy() - (w15[r] * py + (1 - w15[r]) * pz)).max()))
n = len(us); sidx = np.searchsorted(us, seq); rs = np.random.RandomState(5); BI = [rs.randint(0, n, n) for _ in range(1000)]
def mom(p, sub=None):
    out = np.zeros((n, 2, 6)); mk = np.ones(len(yy)) if sub is None else sub.astype(float)
    for k in (0, 1):
        w = np.abs(yy[:, k]) * mk; cols = [w, w * yy[:, k], w * p[:, k], w * yy[:, k] ** 2, w * p[:, k] ** 2, w * yy[:, k] * p[:, k]]
        for j, c in enumerate(cols): out[:, k, j] = np.bincount(sidx, weights=c, minlength=n)
    return out
def sc(Mm):
    o = []
    for k in (0, 1):
        s, sy, sp_, syy, spp, syp = Mm[:, k].sum(0); cov = syp / s - sy * sp_ / s ** 2; o.append(cov / np.sqrt(max((syy / s - (sy / s) ** 2) * (spp / s - (sp_ / s) ** 2), 1e-30)))
    return float(np.mean(o))
def gate(m0, t0=100.0, t1=300.0): return np.where(age <= t0, m0, np.where(age >= t1, 0.0, m0 * (t1 - age) / (t1 - t0)))[:, None]
GR = [0.0, 0.2, 0.4, 0.55, 0.7, 0.85, 1.0]; subs = {'r0': None, 'age<20': age < 20, '20-100': (age >= 20) & (age < 100), '100-300': (age >= 100) & (age < 300), '>=300': age >= 300}
print('minGRU pair alone:', ' '.join(f'{k} {sc(mom(pm, s)):.4f}' for k, s in subs.items()))
print('WL5 alone by w   :'); 
for w in GR: print(f'   w {w:.2f}: ' + ' '.join(f'{k} {sc(mom(w * py + (1 - w) * pz, s)):.4f}' for k, s in subs.items()))
for m0 in (0.5, 0.65):
    mg = gate(m0); base = (1 - mg) * pm + mg * (w15[r] * py + (1 - w15[r]) * pz); M0 = mom(base)
    print(f'gated mix (WL share {m0} up to 100 rows -> 0 at 300), default w {w15[r]:.2f}: r0 {sc(M0):.5f};  difference in 1e-4 by w (bootstrap sd; P>0):')
    for w in GR:
        p = (1 - mg) * pm + mg * (w * py + (1 - w) * pz); M1 = mom(p); d = np.array([sc(M1[i]) - sc(M0[i]) for i in BI])
        print(f'   w {w:.2f}: {(sc(M1) - sc(M0)) * 1e4:+6.1f} ({d.std() * 1e4:4.1f}; {np.mean(d > 0):.2f})   age<20 {(sc(mom(p, subs["age<20"])) - sc(mom(base, subs["age<20"]))) * 1e4:+6.1f}  20-100 {(sc(mom(p, subs["20-100"])) - sc(mom(base, subs["20-100"]))) * 1e4:+6.1f}')
