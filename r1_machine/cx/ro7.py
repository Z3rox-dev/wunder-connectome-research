"""r3: which taper of the WL4 share goes best with the age-gated z readout of WL5?  honest dump of WL5 (V2 scored rows) + honest WL4 predictions (blended readout).
all variants use the readout gate 100->300 to 0 at T 1.1; differences to the deployed taper (300 -> 1000 to 0.1x) with paired bootstrap."""
import numpy as np, sys, torch
sys.path.insert(0, '/workspace/cx')
from fbm import RV, age_all, D, CLIP, CLU, PRED
torch.set_num_threads(16)
z = np.load('/dev/shm/lvl/dumpW5T.npz'); seq = z['seq']; row = z['row']; O = torch.from_numpy(z['out'].astype(np.float32)); spr = torch.from_numpy(z['spr']); H = int(z['hz']); NY, NZ = 15, 32; NT = NY + NZ
m1r = torch.from_numpy(z['m1r']); m0r = torch.from_numpy(z['m0r']); w15 = z['w15']; zg = torch.from_numpy(z['z_grid']); zu = z['z_units']
Y = np.load(D + 'valid_y.npy', mmap_mode='r'); AG = age_all(); P4 = np.load(PRED + 'STW4T_s96.npy', mmap_mode='r'); r = 3
idx = np.flatnonzero(RV[seq] == r); sq = seq[idx]; rw = row[idx]; us = np.unique(sq); yy = np.zeros((len(idx), 2)); age = np.zeros(len(idx)); p4 = np.zeros((len(idx), 2))
for s in us: i = sq == s; yy[i] = np.clip(np.asarray(Y[s]).astype(np.float64)[rw[i]], -CLIP, CLIP); a = np.asarray(AG[s])[rw[i]]; age[i] = np.where(a == 99999, rw[i], a); p4[i] = np.clip(np.asarray(P4[s]).astype(np.float64)[rw[i]], -CLIP, CLIP)
lgc = O[idx][:, 2 + 2 * NT:2 + 2 * NT + H * 2 * NT].reshape(-1, H, 2, NT); gl = O[idx][:, -H:]; sp = spr[idx]; T = 1.1
g = torch.softmax(gl, -1)[:, :, None, None]; pr_y = (g * torch.softmax(lgc[..., :NY] / T, -1)).sum(1); pr_z = (g * torch.softmax(lgc[..., NY:] / T, -1)).sum(1)
py = ((pr_y * m1r[r][None]).sum(-1) / ((pr_y * m0r[r][None]).sum(-1) + 1e-4)).numpy().astype(np.float64)
yk = (float(zu[r]) * (zg[None, None, :] - sp[:, None, None])).clamp(-CLIP, CLIP); pz = ((pr_z * (yk.abs() * yk)).sum(-1) / ((pr_z * yk.abs()).sum(-1) + 1e-4)).numpy().astype(np.float64)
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
        s, sy, sp_, syy, spp, syp = Mm[:, k].sum(0); cov = syp / s - sy * sp_ / s ** 2; o.append(cov / np.sqrt(max((syy / s - (sy / s) ** 2) * (spp / s - (sp_ / s) ** 2), 1e-30)))
    return float(np.mean(o))
def ramp(a0, a1, v0, v1): return np.where(age <= a0, v0, np.where(age >= a1, v1, v0 + (v1 - v0) * (age - a0) / max(a1 - a0, 1)))[:, None]
wd = float(w15[r]); wr = ramp(100, 300, wd, 0.0); p5 = wr * py + (1 - wr) * pz
def pack(w4): return (1 - w4) * p5 + w4 * p4
variants = {'RT105 (no rules)': None, 'RT107 rules (z + taper)': 'rt107', 'reverse: w15 .4->.8 over 100->300': 'rv1', 'reverse: WL4 .45->.7 over 300->1000': 'rv2', 'reverse both': 'rv3', 'reverse mild: w15 ->.6, WL4 ->.55': 'rv4'}
def build(v):
    wy = ramp(100, 300, wd, 0.0) if v == 'rt107' else (ramp(100, 300, wd, 0.8) if v in ('rv1', 'rv3') else (ramp(100, 300, wd, 0.6) if v == 'rv4' else ramp(0, 1, wd, wd)))
    w4 = ramp(300, 1000, .45, .045) if v == 'rt107' else (ramp(300, 1000, .45, .7) if v in ('rv2', 'rv3') else (ramp(300, 1000, .45, .55) if v == 'rv4' else ramp(0, 1, .45, .45)))
    p5v = wy * py + (1 - wy) * pz; return (1 - w4) * p5v + w4 * p4
base = build(None); subs = {'r3': (None, None), 'no c1': ((clu != 1)[sidx], None), 'c0': ((clu == 0)[sidx], None), 'c2': ((clu == 2)[sidx], None), 'c1': ((clu == 1)[sidx], None), 'no c1 QW': ((clu != 1)[sidx], [1, 1, 1, 3, 5]), '100-300': ((age >= 100) & (age < 300), None), '300-1k': ((age >= 300) & (age < 1000), None), '>=1k': (age >= 1000, None)}
print(f'{"variant":40s}' + ''.join(f'{k:>22s}' for k in subs))
for vn, w4 in variants.items():
    p = build(w4); line = f'{vn:40s}'
    for sn, (sb, cw) in subs.items():
        M0 = mom(base, sb, cw); M1 = mom(p, sb, cw); d = np.array([sc(M1[i]) - sc(M0[i]) for i in BI]); line += f'  {(sc(M1) - sc(M0)) * 1e4:+6.1f} ({d.std() * 1e4:4.1f};{np.mean(d > 0):.2f})'
    print(line)
print('RT105-like scores:', ' '.join(f'{sn} {sc(mom(base, sb, cw)):.4f}' for sn, (sb, cw) in subs.items()))
