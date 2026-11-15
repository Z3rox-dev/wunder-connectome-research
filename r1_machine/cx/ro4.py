"""age-gated readout mix on r3: w15 = default up to A0 rows since the last i0 quote change, linear to W_OLD at A1, then W_OLD.
honest WL5 student (dump on V2 scored rows), temperature T on the per-bucket logits as in production (1.1), alone and inside the deployed
pair with the age-tapered WL4 share (.45 up to 300 rows, linear to .045 at 1000).  paired bootstrap over sequences; sub-markets and age cells."""
import numpy as np, sys, torch
sys.path.insert(0, '/workspace/cx')
from fbm import RV, age_all, D, CLIP, CLU, PRED
torch.set_num_threads(16)
z = np.load('/dev/shm/lvl/dumpW5T.npz'); seq = z['seq']; row = z['row']; O = torch.from_numpy(z['out'].astype(np.float32)); spr = torch.from_numpy(z['spr']); H = int(z['hz']); NY, NZ = 15, 32; NT = NY + NZ
m1r = torch.from_numpy(z['m1r']); m0r = torch.from_numpy(z['m0r']); w15 = z['w15']; zg = torch.from_numpy(z['z_grid']); zu = z['z_units']
Y = np.load(D + 'valid_y.npy', mmap_mode='r'); AG = age_all(); P4 = np.load(PRED + 'STW4T_s96.npy', mmap_mode='r'); r = 3
idx = np.flatnonzero(RV[seq] == r); sq = seq[idx]; rw = row[idx]; us = np.unique(sq); yy = np.zeros((len(idx), 2)); age = np.zeros(len(idx)); p4 = np.zeros((len(idx), 2))
for s in us: i = sq == s; yy[i] = np.clip(np.asarray(Y[s]).astype(np.float64)[rw[i]], -CLIP, CLIP); a = np.asarray(AG[s])[rw[i]]; age[i] = np.where(a == 99999, rw[i], a); p4[i] = np.clip(np.asarray(P4[s]).astype(np.float64)[rw[i]], -CLIP, CLIP)
lgc = O[idx][:, 2 + 2 * NT:2 + 2 * NT + H * 2 * NT].reshape(-1, H, 2, NT); gl = O[idx][:, -H:]; sp = spr[idx]
def readout(T):
    g = torch.softmax(gl, -1)[:, :, None, None]
    pr_y = (g * torch.softmax(lgc[..., :NY] / T, -1)).sum(1); pr_z = (g * torch.softmax(lgc[..., NY:] / T, -1)).sum(1)
    py = (pr_y * m1r[r][None]).sum(-1) / ((pr_y * m0r[r][None]).sum(-1) + 1e-4)
    yk = (float(zu[r]) * (zg[None, None, :] - sp[:, None, None])).clamp(-CLIP, CLIP); pz = (pr_z * (yk.abs() * yk)).sum(-1) / ((pr_z * yk.abs()).sum(-1) + 1e-4)
    return py.numpy().astype(np.float64), pz.numpy().astype(np.float64)
n = len(us); sidx = np.searchsorted(us, sq); clu = CLU[us]; rs = np.random.RandomState(5); BI = [rs.randint(0, n, n) for _ in range(1000)]
def mom(p, sub=None, cw=None):
    out = np.zeros((n, 2, 6)); mk = np.ones(len(yy)) if sub is None else sub.astype(float)
    if cw is not None: mk = mk * np.asarray(cw, float)[np.digitize(age, [20, 100, 300, 1000])]
    for k in (0, 1):
        w = np.abs(yy[:, k]) * mk; cols = [w, w * yy[:, k], w * p[:, k], w * yy[:, k] ** 2, w * p[:, k] ** 2, w * yy[:, k] * p[:, k]]
        for j, c in enumerate(cols): out[:, k, j] = np.bincount(sidx, weights=c, minlength=n)
    return out
def sc(Mm):
    o = []
    for k in (0, 1):
        s, sy, sp_, syy, spp, syp = Mm[:, k].sum(0)
        if s <= 0: return float('nan')
        cov = syp / s - sy * sp_ / s ** 2; o.append(cov / np.sqrt(max((syy / s - (sy / s) ** 2) * (spp / s - (sp_ / s) ** 2), 1e-30)))
    return float(np.mean(o))
def wsched(a0, a1, wold, wd): return np.where(age <= a0, wd, np.where(age >= a1, wold, wd + (wold - wd) * (age - a0) / max(a1 - a0, 1)))[:, None]
w4 = np.where(age <= 300, .45, np.where(age >= 1000, .045, .45 * (1 + (.1 - 1) * (age - 300) / 700)))[:, None]
wd = float(w15[r])
for T in (1.1, 1.0):
    py, pz = readout(T); base5 = wd * py + (1 - wd) * pz
    alts = {'z only everywhere': pz, 'gate 100->300 to 0': None, 'gate 20->100 to 0': None, 'gate 300->1000 to 0': None, 'gate 100->300 to 0.15': None}
    for lab, (a0, a1, wo) in (('gate 100->300 to 0', (100, 300, 0.0)), ('gate 20->100 to 0', (20, 100, 0.0)), ('gate 300->1000 to 0', (300, 1000, 0.0)), ('gate 100->300 to 0.15', (100, 300, 0.15))):
        w = wsched(a0, a1, wo, wd); alts[lab] = w * py + (1 - w) * pz
    subs = {'r3': None, 'no c1': (clu != 1)[sidx], 'c0': (clu == 0)[sidx], 'c1': (clu == 1)[sidx], 'c2': (clu == 2)[sidx], 'age<100': age < 100, '100-300': (age >= 100) & (age < 300), '300-1k': (age >= 300) & (age < 1000), '>=1k': age >= 1000}
    for pairlab, mix in (('WL5 alone', lambda p: p), ('tapered pair with WL4', lambda p: (1 - w4) * p + w4 * p4)):
        print(f'\n== T {T}, {pairlab}: difference to the default readout (w {wd:.2f}) in 1e-4 (bootstrap sd; P>0)')
        print(f'{"":10s}' + ''.join(f'{k:>26s}' for k in alts) + '    default')
        for sn, sub in list(subs.items()) + [('r3 quiet-w 1/1/1/3/5', 'QW'), ('no c1 quiet-w', 'QWn')]:
            isq = isinstance(sub, str); cw = [1, 1, 1, 3, 5] if isq else None; sb = (None if sub == 'QW' else (clu != 1)[sidx]) if isq else sub
            M0 = mom(mix(base5), sb, cw); line = f'{sn[:10]:10s}'
            for k in alts:
                M1 = mom(mix(alts[k]), sb, cw); d = np.array([sc(M1[i]) - sc(M0[i]) for i in BI]); d = d[np.isfinite(d)]; line += f'   {(sc(M1) - sc(M0)) * 1e4:+7.1f} ({d.std() * 1e4:5.1f}; {np.mean(d > 0):.2f})'
            print(line + f'   {sc(M0):.4f}')
